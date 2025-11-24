import pandas as pd
import numpy as np
from datetime import datetime

# Carrega dataset brasileirao
def carregar_dataset_br():
    pasta = 'datasets'
    arquivo = r'\base_brasileirao_processada.xlsx'
    df_br = pd.read_excel(pasta+arquivo)
    return df_br

# Carrega dataset copa do brasil
def carregar_dataset_cdb():
    pasta = 'datasets'
    arquivo = r'\base_copadobrasil_processada.xlsx'
    df_cdb = pd.read_excel(pasta+arquivo)
    return df_cdb

# Função para fazer concatenação condicional
def concatenar_condicional(df_brasileirao, df_copa_brasil):
    # Obter lista de times únicos do brasileirão
    times_brasileirao_mandante = df_brasileirao['time_mandante'].unique()
    times_brasileirao_visitante = df_brasileirao['time_visitante'].unique()
    todos_times_brasileirao = set(times_brasileirao_mandante) | set(times_brasileirao_visitante)
    
    # Filtrar jogos da copa do brasil onde pelo menos um time está no brasileirão
    mask_copa_brasil = (
        df_copa_brasil['time_mandante'].isin(todos_times_brasileirao) | 
        df_copa_brasil['time_visitante'].isin(todos_times_brasileirao)
    )
    
    df_copa_filtrado = df_copa_brasil[mask_copa_brasil].copy()
    
    # Concatenar brasileirão com copa do brasil filtrada
    df_concatenado = pd.concat([df_brasileirao, df_copa_filtrado], ignore_index=True)
    
    return df_concatenado, df_copa_filtrado

# Função para preencher colocação mais próxima
def preencher_colocacao_proxima(df):
    # Ordenar por data para busca temporal
    df = df.sort_values('data').reset_index(drop=True)
    
    # Verificar se as colunas de colocação existem
    if 'colocacao_mandante' not in df.columns:
        df['colocacao_mandante'] = np.nan
    if 'colocacao_visitante' not in df.columns:
        df['colocacao_visitante'] = np.nan
    
    # Preencher colocações para cada time
    for idx, row in df.iterrows():
        # Para time mandante
        if pd.isna(row['colocacao_mandante']):
            time_mandante = row['time_mandante']
            data_atual = row['data']
            
            # Buscar colocação mais próxima temporalmente para o time mandante
            colocacao_proxima = buscar_colocacao_proxima(df, time_mandante, data_atual, idx)
            if colocacao_proxima is not None:
                df.at[idx, 'colocacao_mandante'] = colocacao_proxima
        
        # Para time visitante
        if pd.isna(row['colocacao_visitante']):
            time_visitante = row['time_visitante']
            data_atual = row['data']
            
            # Buscar colocação mais próxima temporalmente para o time visitante
            colocacao_proxima = buscar_colocacao_proxima(df, time_visitante, data_atual, idx)
            if colocacao_proxima is not None:
                df.at[idx, 'colocacao_visitante'] = colocacao_proxima
    
    # Preencher valores nulos restantes com 20
    df['colocacao_mandante'] = df['colocacao_mandante'].fillna(20)
    df['colocacao_visitante'] = df['colocacao_visitante'].fillna(20)
    
    return df

def buscar_colocacao_proxima(df, time, data_referencia, idx_atual):
    # Buscar todos os registros do mesmo time (como mandante ou visitante)
    mask_time = (
        (df['time_mandante'] == time) | 
        (df['time_visitante'] == time)
    )
    
    # Excluir o registro atual
    mask_time = mask_time & (df.index != idx_atual)
    
    registros_time = df[mask_time].copy()
    
    if registros_time.empty:
        return None
    
    # Calcular diferença temporal absoluta
    registros_time['diferenca_temporal'] = (registros_time['data'] - data_referencia).abs()
    
    # Buscar registro mais próximo temporalmente
    registro_mais_proximo = registros_time.loc[registros_time['diferenca_temporal'].idxmin()]
    
    # Retornar a colocação do time no registro mais próximo
    if registro_mais_proximo['time_mandante'] == time:
        return registro_mais_proximo['colocacao_mandante']
    else:
        return registro_mais_proximo['colocacao_visitante']

# Carregar datasets
df_brasileirao = carregar_dataset_br()
df_copa_brasil = carregar_dataset_cdb()

# Aplicar concatenação condicional
df_concatenado, df_copa_filtrado = concatenar_condicional(df_brasileirao, df_copa_brasil)

# Aplicar preenchimento de colocação
df_concatenado = preencher_colocacao_proxima(df_concatenado)

# Salvar dataset concatenado
output_file = r'datasets\base_completa_concatenada.xlsx'
df_concatenado.to_excel(output_file, index=False)

print("Bases concatenadas")