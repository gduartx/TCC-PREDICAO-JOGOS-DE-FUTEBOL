import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif

def carregar_dataset():
    arquivo = r'datasets\base_completa_concatenada.xlsx'
    df = pd.read_excel(arquivo)
    return df

def criar_variavel_alvo(df):
    df['resultado'] = 'E'
    mask_mandante = df['gols_mandante'] > df['gols_visitante']
    mask_visitante = df['gols_mandante'] < df['gols_visitante']
    df.loc[mask_mandante, 'resultado'] = 'M'
    df.loc[mask_visitante, 'resultado'] = 'V'
    return df

def preparar_dados_numericos(df):
    df_processed = df.copy()
    colunas_excluir = [
        'gols_mandante', 'gols_visitante', 
        'gols_1_tempo_mandante', 'gols_1_tempo_visitante',
        'resultado'
    ]
    features_df = df_processed.drop(columns=[col for col in colunas_excluir if col in df_processed.columns])
    
    if 'data' in features_df.columns:
        features_df['data'] = pd.to_datetime(features_df['data'])
        features_df['ano'] = features_df['data'].dt.year
        features_df['mes'] = features_df['data'].dt.month
        features_df['dia_semana'] = features_df['data'].dt.dayofweek
        features_df = features_df.drop(columns=['data'])
    
    features_numericas = features_df.select_dtypes(include=[np.number])
    
    for coluna in features_numericas.columns:
        features_numericas[coluna] = features_numericas[coluna].fillna(features_numericas[coluna].median())
    
    return features_numericas

def selecionar_melhores_features(features_df, target):
    mask = ~target.isna()
    features_df = features_df[mask]
    target = target[mask]
    
    n_features = min(15, len(features_df.columns))
    selector = SelectKBest(score_func=f_classif, k=n_features)
    selector.fit(features_df, target)
    
    features_selecionadas = features_df.columns[selector.get_support()]
    scores = selector.scores_[selector.get_support()]
    
    features_com_scores = pd.DataFrame({
        'feature': features_selecionadas,
        'score': scores
    }).sort_values('score', ascending=False)
    
    return features_selecionadas, features_com_scores

def calcular_forma_recente(df_original, time, data_atual, num_jogos=5):
    jogos_time = df_original[((df_original['time_mandante'] == time) | (df_original['time_visitante'] == time)) & 
                    (df_original['data'] < data_atual)].copy()
    
    if len(jogos_time) == 0:
        return 0
    
    jogos_time = jogos_time.sort_values('data').tail(num_jogos)
    
    pontos = 0
    for _, jogo in jogos_time.iterrows():
        if jogo['time_mandante'] == time:
            if jogo['gols_mandante'] > jogo['gols_visitante']:
                pontos += 3
            elif jogo['gols_mandante'] == jogo['gols_visitante']:
                pontos += 1
        else:
            if jogo['gols_visitante'] > jogo['gols_mandante']:
                pontos += 3
            elif jogo['gols_visitante'] == jogo['gols_mandante']:
                pontos += 1
    
    return pontos

def calcular_forma_recente_arbitro(df_original, arbitro, data_atual, num_jogos=5):
    jogos_arbitro = df_original[(df_original['arbitro'] == arbitro) & 
                       (df_original['data'] < data_atual)].copy()
    
    if len(jogos_arbitro) == 0:
        return 0
    
    jogos_arbitro = jogos_arbitro.sort_values('data').tail(num_jogos)
    
    pontos = 0
    for _, jogo in jogos_arbitro.iterrows():
        if jogo['gols_mandante'] > jogo['gols_visitante']:
            pontos += 3
        elif jogo['gols_mandante'] == jogo['gols_visitante']:
            pontos += 1
    
    return pontos

def calcular_saldo_temporada(df_original, time, ano, data_atual):
    jogos_time = df_original[((df_original['time_mandante'] == time) | (df_original['time_visitante'] == time)) & 
                    (df_original['ano_campeonato'] == ano) & 
                    (df_original['data'] < data_atual)].copy()
    
    if len(jogos_time) == 0:
        return 0
    
    gols_pro = 0
    gols_contra = 0
    
    for _, jogo in jogos_time.iterrows():
        if jogo['time_mandante'] == time:
            gols_pro += jogo['gols_mandante']
            gols_contra += jogo['gols_visitante']
        else:
            gols_pro += jogo['gols_visitante']
            gols_contra += jogo['gols_mandante']
    
    return gols_pro - gols_contra

def calcular_desempenho_mando(df_original, time, condicao, data_atual):
    if condicao == 'mandante':
        jogos = df_original[(df_original['time_mandante'] == time) & (df_original['data'] < data_atual)].copy()
    else:
        jogos = df_original[(df_original['time_visitante'] == time) & (df_original['data'] < data_atual)].copy()
    
    if len(jogos) == 0:
        return 0
    
    pontos_obtidos = 0
    for _, jogo in jogos.iterrows():
        if condicao == 'mandante':
            if jogo['gols_mandante'] > jogo['gols_visitante']:
                pontos_obtidos += 3
            elif jogo['gols_mandante'] == jogo['gols_visitante']:
                pontos_obtidos += 1
        else:
            if jogo['gols_visitante'] > jogo['gols_mandante']:
                pontos_obtidos += 3
            elif jogo['gols_visitante'] == jogo['gols_mandante']:
                pontos_obtidos += 1
    
    total_possivel = len(jogos) * 3
    aproveitamento = (pontos_obtidos / total_possivel) * 100 if total_possivel > 0 else 0
    
    return aproveitamento

def calcular_features_derivadas(df_selecionado, df_original):
    df_final = df_selecionado.copy()
    
    forma_recente_mandante = []
    forma_recente_visitante = []
    forma_recente_arbitro_lista = []
    saldo_temporada_mandante = []
    saldo_temporada_visitante = []
    desempenho_mando_mandante = []
    desempenho_mando_visitante = []
    
    for idx, row in df_original.iterrows():
        forma_recente_mandante.append(calcular_forma_recente(df_original, row['time_mandante'], row['data']))
        forma_recente_visitante.append(calcular_forma_recente(df_original, row['time_visitante'], row['data']))
        forma_recente_arbitro_lista.append(calcular_forma_recente_arbitro(df_original, row['arbitro'], row['data']))
        saldo_temporada_mandante.append(calcular_saldo_temporada(df_original, row['time_mandante'], row['ano_campeonato'], row['data']))
        saldo_temporada_visitante.append(calcular_saldo_temporada(df_original, row['time_visitante'], row['ano_campeonato'], row['data']))
        desempenho_mando_mandante.append(calcular_desempenho_mando(df_original, row['time_mandante'], 'mandante', row['data']))
        desempenho_mando_visitante.append(calcular_desempenho_mando(df_original, row['time_visitante'], 'visitante', row['data']))
    
    df_final['forma_recente_mandante'] = forma_recente_mandante
    df_final['forma_recente_visitante'] = forma_recente_visitante
    df_final['forma_recente_arbitro'] = forma_recente_arbitro_lista
    df_final['saldo_temporada_mandante'] = saldo_temporada_mandante
    df_final['saldo_temporada_visitante'] = saldo_temporada_visitante
    df_final['desempenho_mando_mandante'] = desempenho_mando_mandante
    df_final['desempenho_mando_visitante'] = desempenho_mando_visitante
    
    return df_final

def main():
    df_original = carregar_dataset()
    df_original = criar_variavel_alvo(df_original)
    
    features_numericas = preparar_dados_numericos(df_original)
    target = df_original['resultado']
    
    features_selecionadas, features_com_scores = selecionar_melhores_features(features_numericas, target)
    
    df_com_features_selecionadas = df_original[['resultado'] + list(features_selecionadas)].copy()
    
    df_final = calcular_features_derivadas(df_com_features_selecionadas, df_original)
    
    features_derivadas = ['forma_recente_mandante', 'forma_recente_visitante', 'forma_recente_arbitro',
                         'saldo_temporada_mandante', 'saldo_temporada_visitante',
                         'desempenho_mando_mandante', 'desempenho_mando_visitante']
    
    for feature in features_derivadas:
        df_final[feature] = df_final[feature].fillna(0)
    
    features_com_scores.to_excel('datasets\\melhores_features_numericas.xlsx', index=False)
    df_final.to_excel('datasets\\dataset_consolidado_final.xlsx', index=False)
    
    return df_final, features_com_scores

df_final, features_com_scores = main()