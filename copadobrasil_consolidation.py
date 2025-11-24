import pandas as pd
import numpy as np
from datetime import datetime

#carrega dataset
def carrega_dataset():
    
    #pasta e nome do arquivo com dataset
    pasta = 'datasets'
    arquivo = r'\base_copadobrasil.xlsx'

    df = pd.read_excel(pasta+arquivo)

    return df

#Aplicação das funções de pre-processamento dos dados
def preprocessar_dataset(df):
# pre processamentos:
#     1. Converter coluna data para datetime
#     2. Filtrar registros com ano_campeonato ≥ 2017
#     3. Processar publico_max (máximo do estádio no ano; caso ausente, usar máximo geral do estádio)
#     4. Processar publico (média do ano considerando time mandante, estádio e ano)
#     5. Preencher técnicos (função externa)
#     6. Formatar e preencher valores das equipe titulares (função externa)
#     7. Preencher idades das equipes titulares (função externa)
#     8. Preencher gols faltantes com 0
#     9. Processar estatísticas do jogo (médias anuais por time)
#     10. Arredondar valores float para 1 casa decimal
    
    #Colunas que não existem na base do brasileirao e nao serao utilizadas nas predições
    colunas_remover = ['horario', 'fase', 'tipo_fase', 'penalti', 'gols_penalti_mandante', 'gols_penalti_visitante']
    
    df = df.drop(columns=colunas_remover)


    #criação de colunas que serão preenchidas/calculadas pós concatenação (as duas colocacoes com info mais proxima do time retroativa e rodada com a mais proxima)
    df['colocacao_mandante'] = np.nan
    df['colocacao_visitante'] = np.nan
    df['rodada'] = np.nan


    #1
    df['data'] = pd.to_datetime(df['data'], errors='coerce')
    
    #2
    df = df[df['ano_campeonato'] >= 2017].copy()
    
    #3
    df['publico_max'] = df.groupby(['estadio', 'ano_campeonato'])['publico'].transform('max')
    # para quando publico_max do ano é vazio - busca o maior possivel em todo dataset
    estadio_max = df.groupby('estadio')['publico'].max()
    mask = df['publico_max'].isna()
    df.loc[mask, 'publico_max'] = df.loc[mask, 'estadio'].map(estadio_max)
    df['publico_max'] = df['publico_max'].fillna(10000)

    #4
    publico_media = df.groupby(['time_mandante', 'estadio', 'ano_campeonato'])['publico'].transform('mean')
    df['publico'] = df['publico'].fillna(publico_media)

    #5
    df = preencher_tecnicos(df)

    #6
    df = preencher_valores(df)
    
    #7
    df = preencher_idades(df)

    #8
    colunas_gols = [
        'gols_mandante', 'gols_visitante',
        'gols_1_tempo_mandante', 'gols_1_tempo_visitante'
    ]
    for coluna in colunas_gols:
        if coluna in df.columns:
            df[coluna] = df[coluna].fillna(0).astype(int)
    
    #9
    df = preencher_estatisticas_jogo(df)
    
    #10
    df = arredondar_decimais(df)
    
    return df

# Preenche Tecnicos faltantes com o mais proximo retroativamente
def preencher_tecnicos(df):
# Preencher tecnico mais recente com data retroativa:
#   1. Ordena o dataset cronologicamente e recria um indice
#   2. Para cada tecnico (mandante e visitante) busca o tecnico do mesmo time com data menor mais próxima

    #1
    df = df.sort_values('data').reset_index(drop=True)

    #2
    # Para técnico mandante
    for idx, row in df[df['tecnico_mandante'].isna()].iterrows():
        time = row['time_mandante']
        data_atual = row['data']

        # Buscar técnicos do mesmo time com data anterior mais próxima
        tecnicos_anteriores = df[
            (df['time_mandante'] == time) &
            (df['data'] < data_atual) &
            (df['tecnico_mandante'].notna())
        ]

        if not tecnicos_anteriores.empty:
            # Encontrar a data mais próxima
            tecnicos_anteriores = tecnicos_anteriores.copy()
            tecnicos_anteriores['diferenca_data'] = (data_atual - tecnicos_anteriores['data']).abs()
            tecnico_mais_proximo = tecnicos_anteriores.loc[tecnicos_anteriores['diferenca_data'].idxmin()]
            df.at[idx, 'tecnico_mandante'] = tecnico_mais_proximo['tecnico_mandante']

    # Para técnico visitante
    for idx, row in df[df['tecnico_visitante'].isna()].iterrows():
        time = row['time_visitante']
        data_atual = row['data']

        # Buscar técnicos do mesmo time com data anterior mais próxima
        tecnicos_anteriores = df[
            (df['time_visitante'] == time) &
            (df['data'] < data_atual) &
            (df['tecnico_visitante'].notna())
        ]

        if not tecnicos_anteriores.empty:
            # Encontrar a data mais próxima
            tecnicos_anteriores = tecnicos_anteriores.copy()
            tecnicos_anteriores['diferenca_data'] = (data_atual - tecnicos_anteriores['data']).abs()
            tecnico_mais_proximo = tecnicos_anteriores.loc[tecnicos_anteriores['diferenca_data'].idxmin()]
            df.at[idx, 'tecnico_visitante'] = tecnico_mais_proximo['tecnico_visitante']


    return df 

# Formata valores da equipe 
def formatar_valor_equipe(valor):
    if pd.isna(valor):
        return valor

    return int(valor)

# Aplica formatação e preenche valores faltantes
def preencher_valores(df):

    # ---------- Formatando valores ----------
    if 'valor_equipe_titular_mandante' in df.columns:
        df['valor_equipe_titular_mandante'] = df['valor_equipe_titular_mandante'].apply(formatar_valor_equipe)

    if 'valor_equipe_titular_visitante' in df.columns:
        df['valor_equipe_titular_visitante'] = df['valor_equipe_titular_visitante'].apply(formatar_valor_equipe)

    # ---------- Preenchendo valores (médias por ano) ----------
    if 'valor_equipe_titular_mandante' in df.columns:
        medias = df.groupby(['time_mandante'])['valor_equipe_titular_mandante'].transform('mean')
        df['valor_equipe_titular_mandante'] = df['valor_equipe_titular_mandante'].fillna(medias.round().astype('Int64'))
        # Preencher valores restantes com 5.000.000
        df['valor_equipe_titular_mandante'] = df['valor_equipe_titular_mandante'].fillna(5000000)

    if 'valor_equipe_titular_visitante' in df.columns:
        medias = df.groupby(['time_visitante'])['valor_equipe_titular_visitante'].transform('mean')
        df['valor_equipe_titular_visitante'] = df['valor_equipe_titular_visitante'].fillna(medias.round().astype('Int64'))
        # Preencher valores restantes com 5.000.000
        df['valor_equipe_titular_visitante'] = df['valor_equipe_titular_visitante'].fillna(5000000)

    return df

#Preenhce idades faltantes
def preencher_idades(df):
    # Converter colunas de idade para numérico (corrige o erro de tipo object)
    if 'idade_media_titular_mandante' in df.columns:
        df['idade_media_titular_mandante'] = pd.to_numeric(df['idade_media_titular_mandante'], errors='coerce')
        # idade_mandante_media = df.groupby(['time_mandante', 'ano_campeonato'])['idade_media_titular_mandante'].transform('mean')
        idade_mandante_media = df.groupby(['time_mandante'])['idade_media_titular_mandante'].transform('mean')
        df['idade_media_titular_mandante'] = df['idade_media_titular_mandante'].fillna(idade_mandante_media)
        df['idade_media_titular_mandante'] = df['idade_media_titular_mandante'].fillna(df['idade_media_titular_mandante'].mean())

    if 'idade_media_titular_visitante' in df.columns:
        df['idade_media_titular_visitante'] = pd.to_numeric(df['idade_media_titular_visitante'], errors='coerce')
        # idade_visitante_media = df.groupby(['time_visitante', 'ano_campeonato'])['idade_media_titular_visitante'].transform('mean')
        idade_visitante_media = df.groupby(['time_visitante'])['idade_media_titular_visitante'].transform('mean')
        df['idade_media_titular_visitante'] = df['idade_media_titular_visitante'].fillna(idade_visitante_media)
        df['idade_media_titular_visitante'] = df['idade_media_titular_visitante'].fillna(df['idade_media_titular_visitante'].mean())

    
    return df

#Preencher estatísticas do jogo com médias do ano
def preencher_estatisticas_jogo(df):
    # variáveis que, quando faltantes, podem ser preenchidas com a media do ano por time | casos nulos pós tentativa de media por time/ano serão preenchidos com a media geral para mandante e visitante respectivamente
    estatisticas = [
        'escanteios_mandante', 'escanteios_visitante',
        'faltas_mandante', 'faltas_visitante',
        'chutes_bola_parada_mandante', 'chutes_bola_parada_visitante',
        'defesas_mandante', 'defesas_visitante',
        'impedimentos_mandante', 'impedimentos_visitante',
        'chutes_mandante', 'chutes_visitante',
        'chutes_fora_mandante', 'chutes_fora_visitante'
    ]

    # Processar faltas primeiro (limpeza específica)
    df = processar_faltas(df)

    for estatistica in estatisticas:
        if estatistica in df.columns:
            # Para estatísticas do mandante
            if 'mandante' in estatistica:
                media_mandante = df.groupby(['time_mandante', 'ano_campeonato'])[estatistica].transform('mean')
                # Arredondar para inteiro mantendo a escala original
                media_mandante = media_mandante.round().astype('Int64')
                df[estatistica] = df[estatistica].fillna(media_mandante)
                df[estatistica] = df[estatistica].fillna(df[estatistica].mean())

            # Para estatísticas do visitante
            elif 'visitante' in estatistica:
                media_visitante = df.groupby(['time_visitante', 'ano_campeonato'])[estatistica].transform('mean')
                # Arredondar para inteiro mantendo a escala original
                media_visitante = media_visitante.round().astype('Int64')
                df[estatistica] = df[estatistica].fillna(media_visitante)
                df[estatistica] = df[estatistica].fillna(df[estatistica].mean())
    return df

#Processar especificamente as colunas de faltas - remover valores acima de 40 (outliers)
def processar_faltas(df):

    colunas_faltas = ['faltas_mandante', 'faltas_visitante']

    for coluna in colunas_faltas:
        if coluna in df.columns:
            # Verificar valores antes da limpeza
            valores_antes = df[coluna].dropna()
            if len(valores_antes) > 0:

                # Remover valores acima de 40 (definir como NaN)
                mask = df[coluna] > 40
                count_removidos = mask.sum()
                if count_removidos > 0:
                    df.loc[mask, coluna] = np.nan
    return df

#Arredondar todos os valores float para 1 casa decimal
def arredondar_decimais(df):
    # Identificar colunas do tipo float
    colunas_float = df.select_dtypes(include=['float64']).columns

    for coluna in colunas_float:
        df[coluna] = df[coluna].round(1)

    return df


#carregar dataset
df = carrega_dataset()

# Processar dataset
df_preprocessado = preprocessar_dataset(df)

# Filtrar registros com data > 2017
df_final = df_preprocessado[df_preprocessado['data'].dt.year > 2017]

# Salvar em Excel
output_file = r'datasets\base_copadobrasil_processada.xlsx'
df_final.to_excel(output_file, index=False)
print("Dataset Consolidado")