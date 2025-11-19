# team_performance_analyzerPRO.py
ANALISE DE APOSTAS
import pandas as pd
import numpy as np
import streamlit as st
from scipy.stats import poisson

# Configuração da Página Streamlit (A Interface do Aplicativo)
st.set_page_config(layout="wide", page_title="Betano Analyst AI Prototype")

# --- 1. SIMULAÇÃO DE DADOS (Base de Conhecimento da IA) ---

def simular_dados_de_jogos():
    """
    Cria um DataFrame simulando os resultados dos últimos 5 jogos de dois times.
    """
    # Dados Simulados: Time A (Foco em Defesa) e Time B (Foco em Ataque)
    dados_time_a = [
        {'Time': 'Time A', 'Adversario': 'X', 'Gols_Feitos': 2, 'Gols_Sofridos': 1, 'Local': 'C', 'Resultado': 'V'},
        {'Time': 'Time A', 'Adversario': 'Y', 'Gols_Feitos': 1, 'Gols_Sofridos': 1, 'Local': 'F', 'Resultado': 'E'},
        {'Time': 'Time A', 'Adversario': 'Z', 'Gols_Feitos': 0, 'Gols_Sofridos': 2, 'Local': 'C', 'Resultado': 'D'},
        {'Time': 'Time A', 'Adversario': 'W', 'Gols_Feitos': 3, 'Gols_Sofridos': 1, 'Local': 'F', 'Resultado': 'V'},
        {'Time': 'Time A', 'Adversario': 'V', 'Gols_Feitos': 1, 'Gols_Sofridos': 0, 'Local': 'C', 'Resultado': 'V'},
    ]

    dados_time_b = [
        {'Time': 'Time B', 'Adversario': 'P', 'Gols_Feitos': 0, 'Gols_Sofridos': 0, 'Local': 'F', 'Resultado': 'E'},
        {'Time': 'Time B', 'Adversario': 'Q', 'Gols_Feitos': 4, 'Gols_Sofridos': 2, 'Local': 'C', 'Resultado': 'V'},
        {'Time': 'Time B', 'Adversario': 'R', 'Gols_Feitos': 1, 'Gols_Sofridos': 3, 'Local': 'F', 'Resultado': 'D'},
        {'Time': 'Time B', 'Adversario': 'S', 'Gols_Feitos': 2, 'Gols_Sofridos': 1, 'Local': 'C', 'Resultado': 'V'},
        {'Time': 'Time B', 'Adversario': 'T', 'Gols_Feitos': 0, 'Gols_Sofridos': 1, 'Local': 'F', 'Resultado': 'D'},
    ]

    df = pd.DataFrame(dados_time_a + dados_time_b)
    return df

def calcular_medias(df):
    """Calcula as médias de gols feitos e sofridos para cada time (Performance Recente)."""
    medias = df.groupby('Time')[['Gols_Feitos', 'Gols_Sofridos']].mean().reset_index()
    medias.rename(columns={'Gols_Feitos': 'Media_Gols_Feitos_U5', 'Gols_Sofridos': 'Media_Gols_Sofridos_U5'}, inplace=True)
    return medias

# --- 2. MODELO PREDITIVO (Distribuição de Poisson) ---

def calcular_probabilidade_poisson(media_gols_time_a, media_gols_time_b):
    """
    Usa a Distribuição de Poisson para prever a probabilidade de placares.
    
    NOTA: Para simplificação e prototipagem, as médias lambda (gols esperados)
    são as médias dos últimos 5 jogos. Em uma IA completa, elas seriam ajustadas
    pela Força Ofensiva e Defensiva dos times e pela Média da Liga.
    """
    
    # Gols Esperados (Lambda)
    lambda_a = media_gols_time_a 
    lambda_b = media_gols_time_b

    # Cria uma matriz de probabilidades para placares até 5x5
    max_gols = 5
    prob_matrix = np.zeros((max_gols + 1, max_gols + 1))

    for gols_a in range(max_gols + 1):
        for gols_b in range(max_gols + 1):
            # PMF (Probability Mass Function) de Poisson
            prob_a = poisson.pmf(gols_a, lambda_a)
            prob_b = poisson.pmf(gols_b, lambda_b)
            
            # Probabilidade do placar exato (gols_a x gols_b)
            prob_matrix[gols_a, gols_b] = prob_a * prob_b

    return prob_matrix

def calcular_mercados_over_under(prob_matrix):
    """Calcula as probabilidades dos mercados Mais/Menos Gols (Over/Under)."""
    
    # Probabilidade total de gols (soma de todos os placares)
    prob_total = prob_matrix.sum() 
    
    # Over 1.5 Gols (Gols totais >= 2)
    prob_under_1_5 = prob_matrix[0, 0] + prob_matrix[0, 1] + prob_matrix[1, 0]
    prob_over_1_5 = prob_total - prob_under_1_5
    
    # Over 2.5 Gols (Gols totais >= 3)
    prob_under_2_5 = prob_under_1_5
    for i in range(2 + 1):
        for j in range(2 + 1):
             if i + j <= 2:
                 prob_under_2_5 += 0 # Já foi somado
    
    # Recalculando Over 2.5 de forma mais clara
    prob_under_2_5_calc = 0
    for i in range(prob_matrix.shape[0]):
        for j in range(prob_matrix.shape[1]):
            if i + j <= 2:
                prob_under_2_5_calc += prob_matrix[i, j]
                
    prob_over_2_5 = prob_total - prob_under_2_5_calc

    return prob_over_1_5, prob_over_2_5


# --- 3. EXECUÇÃO E INTERFACE STREAMLIT ---

# 1. Coleta e processamento dos dados
df_historico = simular_dados_de_jogos()
df_medias = calcular_medias(df_historico)

# Extrai as médias necessárias para o cálculo de Poisson
media_a_feitos = df_medias[df_medias['Time'] == 'Time A']['Media_Gols_Feitos_U5'].iloc[0]
media_b_feitos = df_medias[df_medias['Time'] == 'Time B']['Media_Gols_Feitos_U5'].iloc[0]


st.title("⚽ Betano Analyst AI: Protótipo de Análise Preditiva")
st.subheader("Simulação: Time A (Casa) vs Time B (Fora)")
st.caption("Este aplicativo roda a lógica Python no backend e usa Streamlit para a interface.")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 📊 Performance Recente (Input da IA)")
    st.dataframe(df_medias, use_container_width=True, hide_index=True)
    
with col2:
    st.markdown("#### 🎯 Gols Esperados (Lambda Poisson)")
    st.info(f"**Time A (Gols Esperados):** {media_a_feitos:.2f}")
    st.info(f"**Time B (Gols Esperados):** {media_b_feitos:.2f}")


# 2. Executa o modelo preditivo de Poisson
prob_matrix = calcular_probabilidade_poisson(media_a_feitos, media_b_feitos)

st.markdown("---")

st.markdown("#### 🧠 Matriz de Probabilidade de Placar Exato (Modelo Poisson)")
st.caption("A probabilidade de cada placar (em percentual).")

# Formata a matriz para melhor visualização
df_prob_matrix = pd.DataFrame(prob_matrix * 100, 
                              index=[f'A: {i}' for i in range(prob_matrix.shape[0])], 
                              columns=[f'B: {j}' for j in range(prob_matrix.shape[1])])

# Aplica um gradiente de cor para destacar as maiores probabilidades
st.dataframe(
    df_prob_matrix.style.background_gradient(cmap='viridis', axis=None, subset=pd.IndexSlice[0:5, 0:5]),
    use_container_width=True,
    precision=2
)


# 3. Cálculo dos Mercados de Apostas (Over/Under)
prob_over_1_5, prob_over_2_5 = calcular_mercados_over_under(prob_matrix)

st.markdown("---")
st.markdown("#### 💰 Sugestões para Bilhetes do Dia (Mercados O/U)")

col_over_1, col_over_2, col_over_3 = st.columns(3)

with col_over_1:
    st.metric(label="Prob. Over 1.5 Gols", value=f"{prob_over_1_5 * 100:.2f}%")
    
with col_over_2:
    st.metric(label="Prob. Over 2.5 Gols", value=f"{prob_over_2_5 * 100:.2f}%")

with col_over_3:
    # A IA precisa de uma odd da Betano para comparar. Vamos simular uma.
    odd_betano_over_2_5 = 2.10 # Simulação de odd Betano
    prob_implicita = 1 / odd_betano_over_2_5 # 1 / 2.10 = 0.476 (47.6%)
    
    value_bet = (prob_over_2_5 - prob_implicita) * 100 
    
    if value_bet > 0.05:
        st.success(f"VALUE BET IDENTIFICADO! (+{value_bet:.2f}%)")
        st.markdown(f"**Sugestão de Bilhete:** Over 2.5 Gols")
        st.markdown(f"Prob. Calculada da IA: **{prob_over_2_5 * 100:.2f}%**")
        st.markdown(f"Prob. Implícita da Betano (Odd {odd_betano_over_2_5}): **{prob_implicita * 100:.2f}%**")
    else:
        st.warning("Sem Value Bet (Odd simulada não compensa a probabilidade da IA)")
        st.markdown(f"Odd Betano simulada: {odd_betano_over_2_5}")