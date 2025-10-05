# app_ahp_analise.py (Versão corrigida)
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.stats import norm 
import io 

# --- Configurações Iniciais do Streamlit ---
st.set_page_config(
    page_title="Análise Estatística e Pesos de Critérios AHP",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Funções de Ajuda e Lógica do AHP ---

@st.cache_data
def load_data(uploaded_file):
    """Carrega e valida o arquivo CSV com suporte a codificação brasileira."""
    try:
        # Tenta carregar o CSV usando codificação 'latin-1' (comum no Brasil)
        file_content = uploaded_file.getvalue().decode('latin-1')
        df = pd.read_csv(io.StringIO(file_content), sep=';', decimal=',', engine='python')
    except Exception as e:
        st.error(f"Erro ao carregar o arquivo. Verifique o formato CSV (separador: ';', decimal: ',') e a codificação. Detalhes: {e}")
        return None, None

    # Tenta converter todas as colunas para numérico (erros viram NaN)
    df_temp = df.copy()
    for col in df_temp.columns:
        df_temp[col] = pd.to_numeric(df_temp[col], errors='coerce')
        
    # Remove colunas onde todos os valores resultaram em NaN (strings ou datas)
    df_cleaned = df_temp.dropna(axis=1, how='all')

    return df_cleaned, list(df_cleaned.columns)

def get_consistency_index(n):
    """Retorna o Índice de Consistência Aleatório (RI) para uma matriz de tamanho n."""
    ri_values = {
        1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41,
        9: 1.45, 10: 1.49, 11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59
    }
    return ri_values.get(n, 1.59) 

def calculate_ahp(df_comp):
    """Calcula os pesos AHP, λmáx, CI e CR."""
    n = df_comp.shape[0]
    
    col_sums = df_comp.sum(axis=0)
    df_normalized = df_comp / col_sums
    
    weights = df_normalized.mean(axis=1)
    
    w_comp = df_comp.dot(weights)
    lambda_vector = w_comp / weights.replace(0, np.nan) 
    lambda_max = lambda_vector.mean()
    
    CI = (lambda_max - n) / (n - 1)
    RI = get_consistency_index(n)
    CR = CI / RI if RI != 0 else 0.0
    
    results = {
        'weights': weights,
        'lambda_max': lambda_max,
        'CI': CI,
        'CR': CR
    }
    return results

def get_ahp_suggestion_data(df_data_filtered, n_vars, var_names):
    """Gera a matriz de comparação AHP sugerida e a tabela de scores."""
    
    # 1. Métrica: Distância Média a 1 
    mean_dist_to_one = df_data_filtered.abs().sub(1).mean().abs()
    
    # 2. Ranking de Prioridade: Menor distância = Maior Prioridade/Score
    ranked_vars = mean_dist_to_one.sort_values(ascending=True)
    priority_scores = pd.Series(np.arange(n_vars, 0, -1), index=ranked_vars.index)
    
    ordered_var_names = list(ranked_vars.index)

    # 3. Cálculo do CV (Coeficiente de Variação)
    cv_data = df_data_filtered.std() / df_data_filtered.mean().abs()
    
    # 4. Montar a Tabela de Pontuações
    df_scores = pd.DataFrame({
        'CV': [cv_data.get(var, np.nan) for var in ordered_var_names],
        'Distância Média a 1': [mean_dist_to_one.get(var, np.nan) for var in ordered_var_names],
        'Score (inteiro)': [priority_scores.get(var, 0) for var in ordered_var_names]
    }, index=ordered_var_names)
    
    df_scores.index.name = 'Variável'
    
    # 5. Montar a Matriz AHP Sugerida (full_matrix)
    matrix = pd.DataFrame(np.ones((n_vars, n_vars)), index=ordered_var_names, columns=ordered_var_names)

    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            var_i = ordered_var_names[i]
            var_j = ordered_var_names[j]
            
            score_i = priority_scores[var_i]
            score_j = priority_scores[var_j]
            
            # Cálculo da razão: AHP simplificado baseado na razão de scores
            if score_i > score_j:
                ratio = max(1, min(9, round(score_i / score_j)))
                matrix.loc[var_i, var_j] = ratio
                matrix.loc[var_j, var_i] = 1 / ratio
            elif score_j > score_i:
                ratio = max(1, min(9, round(score_j / score_i)))
                matrix.loc[var_i, var_j] = 1 / ratio
                matrix.loc[var_j, var_i] = ratio

    np.fill_diagonal(matrix.values, 1.0)
    full_matrix = matrix.astype(float) 

    return full_matrix, df_scores, ordered_var_names

def to_csv_with_comma_decimal(df_weights, indices):
    """Gera uma string CSV formatada com todos os resultados de pesos e consistência."""
    
    df_export = df_weights.copy()
    
    weights_series = indices['weights'].loc[df_export.index]
    df_export.insert(0, 'Peso Bruto', weights_series)
    
    df_export.index.name = 'Critério'
    df_export.columns = ['Peso Bruto', 'Peso (%)', 'Classificação']
    
    # Preparar o DataFrame de Índices de Consistência
    df_indices = pd.DataFrame({
        'Critério': ['Lambda Max', 'CI', 'CR'],
        'Peso Bruto': [indices['lambda_max'], indices['CI'], indices['CR']],
        'Peso (%)': ['-', '-', '-'],
        'Classificação': ['-', '-', '-']
    }).set_index('Critério')
    
    df_final = pd.concat([df_export, df_indices])
    
    # Formatação para string (garantir vírgula decimal)
    df_final['Peso Bruto'] = df_final['Peso Bruto'].apply(lambda x: f"{x:.4f}" if isinstance(x, (int, float)) and pd.notna(x) else x)
    df_final['Peso (%)'] = df_final['Peso (%)'].apply(lambda x: f"{x:.2f}%" if isinstance(x, (int, float)) and pd.notna(x) else x)

    df_final.loc[df_final['Peso (%)'] == 'nan%', 'Peso (%)'] = '-'

    csv_string = df_final.to_csv(sep=';', index=True)
    
    # Substituir o separador decimal de PONTO para VÍRGULA em toda a string
    csv_string_final = csv_string.replace('.', ',')
    
    return csv_string_final


# --- Interface do Streamlit ---

st.title("📊 Análise Estatística e Pesos AHP de Critérios")
st.markdown("Este aplicativo permite carregar um CSV para análise descritiva e cálculo de pesos de critérios usando o **Método AHP**.")

# --- Inicialização do Estado da Sessão ---
if 'all_data' not in st.session_state:
    st.session_state.all_data = pd.DataFrame()
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'df_data_filtered' not in st.session_state:
    st.session_state.df_data_filtered = pd.DataFrame()
if 'df_ahp_full' not in st.session_state: 
    st.session_state.df_ahp_full = pd.DataFrame()
if 'df_scores' not in st.session_state:
    st.session_state.df_scores = pd.DataFrame()
if 'ahp_order' not in st.session_state:
    st.session_state.ahp_order = []
    
# ----------------------------------------------------
# 1. Carregamento e Preparação de Dados (Passo 1)
# ----------------------------------------------------
st.header("1. Carregamento e Preparação de Dados")
st.markdown("""
    **Formato CSV Obrigatório:**
    * **Separador de Colunas:** Ponto e Vírgula (`;`)
    * **Separador Decimal:** Vírgula (`,`)
    * **Codificação:** Suporte a **Latin-1** (comum em arquivos brasileiros).
""")

uploaded_file = st.file_uploader("Escolher Arquivo CSV", type=['csv'])

if uploaded_file is not None:
    df_all, all_cols = load_data(uploaded_file)
    
    if df_all is not None and not df_all.empty:
        st.session_state.all_data = df_all
        st.session_state.data_loaded = True
        
        st.success(f"Arquivo carregado com sucesso! **{len(all_cols)}** variáveis detectadas e **{df_all.shape[0]}** linhas.")
        
        st.subheader("Seleção de Variáveis para Análise AHP")
        
        numeric_cols = all_cols 
        
        selected_vars = st.multiselect(
            "Selecione as Variáveis (Critérios) que farão parte da análise AHP:",
            options=numeric_cols,
            default=numeric_cols[:min(3, len(numeric_cols))], 
            key='selected_vars_key'
        )
        
        if selected_vars:
            df_filtered = st.session_state.all_data[selected_vars].dropna(how='any')
            
            if df_filtered.empty:
                st.error("Nenhuma linha válida após filtrar as variáveis selecionadas (todos os valores são NaN em alguma das colunas).")
                st.session_state.df_data_filtered = pd.DataFrame()
            else:
                st.session_state.df_data_filtered = df_filtered
                
                n_vars_filtered = df_filtered.shape[1]
                n_rows_valid = df_filtered.shape[0]
                st.info(f"Análise AHP será realizada com **{n_vars_filtered}** variáveis selecionadas e **{n_rows_valid}** linhas válidas.")
                
                # --- INICIALIZAÇÃO CRÍTICA DA MATRIZ ---
                current_vars = list(st.session_state.df_ahp_full.columns)
                
                # Checa se a seleção de variáveis mudou ou se a matriz está vazia
                if set(current_vars) != set(selected_vars) or st.session_state.df_ahp_full.empty:
                    # Inicializa a matriz COMPLETA com 1.0 na diagonal e NaN no restante (para edição manual)
                    df_init = pd.DataFrame(np.nan, index=selected_vars, columns=selected_vars)
                    np.fill_diagonal(df_init.values, 1.0)
                    
                    # FORÇA O TIPO DE DADO PARA FLOAT
                    st.session_state.df_ahp_full = df_init.astype(float) 
                    
                    st.session_state.df_scores = pd.DataFrame() # Reseta o score
                    st.session_state.ahp_order = selected_vars # Ordem inicial é a ordem de seleção
                    
        else:
            st.warning("Selecione pelo menos duas variáveis para continuar com a análise.")
            st.session_state.df_data_filtered = pd.DataFrame()
    else:
        st.session_state.data_loaded = False
        st.session_state.all_data = pd.DataFrame()

# ----------------------------------------------------
# INÍCIO DOS PASSOS DE ANÁLISE
# ----------------------------------------------------
if st.session_state.data_loaded and not st.session_state.df_data_filtered.empty:
    
    df_data_filtered = st.session_state.df_data_filtered
    var_names = list(df_data_filtered.columns)
    n_vars = len(var_names)

    if n_vars < 2:
        st.error("Selecione pelo menos duas variáveis para realizar a Análise AHP.")
        st.stop()

    st.markdown("---")
    
    # ----------------------------------------------------
    # 2. Análise Estatística Descritiva (Passo 2) 
    # ----------------------------------------------------
    st.header("2. Análise Estatística Descritiva")

    df_desc_basic = df_data_filtered.describe().T
    
    # Cálculo do CV (Coeficiente de Variação)
    cv_data = df_data_filtered.std() / df_data_filtered.mean().abs()

    df_desc_final = df_desc_basic[['mean', '50%', 'std', 'min', 'max', '25%', '75%']].copy()
    df_desc_final.columns = ['Média', 'Mediana', 'Desvio Padrão', 'Mínimo', 'Máximo', 'Q1', 'Q3']

    df_desc_final['CV'] = cv_data
    col_order = ['Média', 'Mediana', 'Desvio Padrão', 'CV', 'Mínimo', 'Máximo', 'Q1', 'Q3']
    df_desc_final = df_desc_final[col_order]
    df_desc_final['CV'] = df_desc_final['CV'].apply(lambda x: f'{x * 100:.4f}%' if pd.notna(x) else '-') 

    st.dataframe(
        df_desc_final.style.format(precision=4, subset=df_desc_final.columns.drop('CV')), 
        use_container_width=True
    )
    
    st.info("💡 **Coeficiente de Variação (CV):** Variáveis com CV alto têm maior dispersão e podem ser mais discriminatórias.")

    st.markdown("---")

    # ----------------------------------------------------
    # 3. Visualização de Histograma (Passo 3)
    # ----------------------------------------------------
    st.header("3. Visualização de Histograma com Densidade")
    
    selected_variable_viz = st.selectbox(
        "Selecione a Variável para Visualizar:",
        var_names
    )
    
    fig = go.Figure()
    data = df_data_filtered[selected_variable_viz].dropna()
    data = data[np.isfinite(data)] # Apenas valores finitos (números)
    
    if not data.empty:
        fig.add_trace(go.Histogram(
            x=data, histnorm='probability density', name='Histograma', marker_color='#1f77b4', opacity=0.6,
        ))

        if data.std() > 0:
            mu, std = data.mean(), data.std()
            x_range = np.linspace(data.min() - std, data.max() + std, 100)
            density = norm.pdf(x_range, mu, std)
            fig.add_trace(go.Scatter(
                x=x_range, y=density, mode='lines', name='Curva de Densidade (Normal)', line=dict(color='red', width=2)
            ))

        fig.update_layout(
            title=f'Histograma e Curva de Densidade de {selected_variable_viz}',
            xaxis_title=selected_variable_viz, yaxis_title="Densidade", bargap=0.01, showlegend=True
        )
    
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Não há dados válidos para plotar o histograma.")
        
    st.markdown("---")
    
    # ----------------------------------------------------
    # 3.5. Tabela de Pontuações e Sugestão AHP
    # ----------------------------------------------------
    
    st.header("3.5. Tabela de Pontuações e Sugestão AHP")
    
    # Geração inicial da pontuação para que a tabela SEMPRE apareça
    if st.session_state.df_scores.empty or list(st.session_state.df_scores.index) != var_names:
        _, df_scores_initial, ordered_var_names_initial = get_ahp_suggestion_data(df_data_filtered, n_vars, var_names)
        st.session_state.df_scores = df_scores_initial
        st.session_state.ahp_order = ordered_var_names_initial

    # Exibição da Tabela de Pontuações
    if not st.session_state.df_scores.empty:
        st.subheader("Tabela de Pontuações")
        df_scores_display = st.session_state.df_scores.copy()
        df_scores_display['CV'] = df_scores_display['CV'].apply(lambda x: f'{x * 100:.4f}%' if pd.notna(x) else '-')
       
        st.markdown(
            "A variável com o **menor** valor de 'Distância Média a 1' recebe o **maior Score**, sendo sugerida como a mais importante."
        )
        st.dataframe(df_scores_display.style.format(precision=4, subset=['Distância Média a 1']), use_container_width=True)
    
    # Botões de Ação
    col_suggest, col_reset = st.columns(2)

    with col_suggest:
        # Botão de Sugestão Automática
        if st.button("Gerar sugestão de preenchimento da matriz (Automático)", key="btn_ahp_suggest"):
            full_matrix, df_scores, ordered_var_names = get_ahp_suggestion_data(df_data_filtered, n_vars, var_names)
            
            st.session_state.df_ahp_full = full_matrix
            st.session_state.df_scores = df_scores
            st.session_state.ahp_order = ordered_var_names 
            st.success("Matriz de Comparação (Passo 4) preenchida automaticamente com sugestões de pesos.")
            st.rerun() 
            
    with col_reset:
        # Botão para Limpar a Matriz (Permitindo Edição Manual)
        if st.button("Limpar Matriz e Preencher Manualmente", key="btn_ahp_reset"):
            # Cria a matriz inicial de novo (NaNs acima da diagonal, 1.0 na diagonal)
            selected_vars = list(st.session_state.df_ahp_full.columns)
            df_init = pd.DataFrame(np.nan, index=selected_vars, columns=selected_vars)
            np.fill_diagonal(df_init.values, 1.0)
            
            # FORÇA O TIPO DE DADO PARA FLOAT
            st.session_state.df_ahp_full = df_init.astype(float) 
            
            st.session_state.ahp_order = selected_vars # Volta à ordem original de seleção
            st.warning("Matriz limpa. Edite os valores (de 1/9 a 9) no triângulo superior do Passo 4.")
            st.rerun()
            

    st.markdown("---")

    # ----------------------------------------------------
    # 4. Matriz de Comparação Pareada AHP (Passo 4) 
    # ----------------------------------------------------
    st.header("4. Matriz de Comparação Pareada AHP")
    st.markdown("A matriz é exibida na ordem de importância sugerida (ou ordem de seleção, se limpa). **A edição é permitida nos campos vazios do triângulo superior.**")

    # 1. Prepara a matriz para exibição, utilizando a ordem sugerida
    df_ahp_display = st.session_state.df_ahp_full.copy()
    
    # Reordena o DataFrame para garantir a ordem correta
    order_to_use = st.session_state.ahp_order
    if order_to_use and len(order_to_use) == n_vars:
        try:
            df_ahp_display = df_ahp_display.loc[order_to_use, order_to_use]
        except KeyError:
            pass 
    
    # 2. Configura a exibição: Define todas as colunas como editáveis
    # O controle de quais células são realmente editáveis (triângulo superior) será feito
    # apenas na etapa de Sincronização e Recálculo, permitindo que o data_editor funcione.
    col_config = {}
    for col_name in df_ahp_display.columns:
         col_config[col_name] = st.column_config.NumberColumn(
            f"{col_name}", format="%.4f" # Remove disabled=True de todas as colunas para forçar a edição
         )
            
    # 3. Exibe e captura a edição
    edited_df = st.data_editor(
        df_ahp_display, 
        column_config=col_config,
        hide_index=False, 
        num_rows="fixed", 
        use_container_width=True,
        key="ahp_editor"
    )

    # 4. Sincroniza e Recalcula Inversos se houver edição
    # O principal controle é feito aqui: apenas as células do triângulo superior
    # são salvas. As demais (diagonal e inferior) são forçadas a manter seus valores.
    if not edited_df.equals(df_ahp_display):
        
        df_temp = st.session_state.df_ahp_full.copy()
        current_order = edited_df.index.tolist()
        
        # Percorre a matriz para aplicar as regras AHP e sincronizar com o state
        for i in range(n_vars):
            for j in range(n_vars):
                row_name = current_order[i]
                col_name = current_order[j]

                if i == j:
                    # Regra da Diagonal: Força 1.0
                    df_temp.loc[row_name, col_name] = 1.0
                elif j > i:
                    # Regra do Triângulo Superior: Ponto de entrada do usuário
                    new_val = edited_df.loc[row_name, col_name] 
                    new_val_float = pd.to_numeric(new_val, errors='coerce')
                    
                    if pd.notna(new_val_float) and new_val_float != 0 and (1/9 <= new_val_float <= 9):
                        # Valor válido inserido: salva e calcula o inverso
                        df_temp.loc[row_name, col_name] = new_val_float
                        df_temp.loc[col_name, row_name] = 1 / new_val_float 
                    else:
                        # Valor inválido, apagado ou NaN: limpa (deixando NaN)
                        df_temp.loc[row_name, col_name] = np.nan
                        df_temp.loc[col_name, row_name] = np.nan 
                elif j < i:
                    # Regra do Triângulo Inferior: Força o valor do inverso
                    # Garantimos que o triângulo inferior é o inverso do superior na matriz do state
                    if pd.notna(df_temp.loc[col_name, row_name]) and df_temp.loc[col_name, row_name] != 0:
                        df_temp.loc[row_name, col_name] = 1 / df_temp.loc[col_name, row_name]
                    else:
                         df_temp.loc[row_name, col_name] = np.nan

        # Garante que o DataFrame salvo no state é do tipo float e atualiza
        st.session_state.df_ahp_full = df_temp.astype(float) 
        # Força o rerun para o editor ser redesenhado com os valores corrigidos (inversos)
        st.rerun() 

    st.markdown("---")

    # ----------------------------------------------------
    # 5. Cálculo e Resultados do AHP (Passo 5) 
    # ----------------------------------------------------
    st.header("5. Cálculo e Resultados do AHP")
    
    if st.button("Calcular AHP", key="btn_ahp_calc"):
        
        # 1. Checagem de Matriz Vazia/Inválida
        try:
            df_final = st.session_state.df_ahp_full.copy()
            
            # Reordena para cálculo na ordem de exibição atual
            order_to_use = st.session_state.ahp_order 
            if order_to_use and len(order_to_use) == n_vars:
                 df_final = df_final.loc[order_to_use, order_to_use]
                 
            # Converte tudo para numérico (já deve ser float, mas garante)
            df_comp = df_final.apply(pd.to_numeric, errors='coerce')
            
            # Checa se TODOS os campos acima da diagonal foram preenchidos
            for i in range(n_vars):
                for j in range(i + 1, n_vars):
                    if pd.isna(df_comp.iloc[i, j]):
                        var_i = df_comp.index[i]
                        var_j = df_comp.columns[j]
                        raise ValueError(f"O valor na comparação **{var_i}** vs **{var_j}** não foi preenchido.")
            
        except ValueError as e:
            st.error(f"Erro na Matriz de Comparação: {e}. Por favor, insira um número entre 1/9 e 9 nos campos vazios do Passo 4.")
            st.stop()
        except Exception as e:
             st.error(f"Erro inesperado na construção da matriz: {e}")
             st.stop()

        # 2. Executar o Cálculo AHP
        ahp_results = calculate_ahp(df_final)
        weights = ahp_results['weights']
        lambda_max = ahp_results['lambda_max']
        CI = ahp_results['CI']
        CR = ahp_results['CR']

        # --- Exibição da Matriz Pareada Final ---
        st.subheader("Matriz Pareada Final")
        st.dataframe(df_final.style.format(precision=4), use_container_width=True)
        
        # --- Exibição de Pesos e Consistência ---
        st.subheader("Resultados do AHP")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Índices de Consistência") 
            st.metric(label="$\lambda_{máx}$ (Autovalor Máximo)", value=f"{lambda_max:.4f}")
            st.metric(label="CI (Índice de Consistência)", value=f"{CI:.4f}")
            ri_value = get_consistency_index(n_vars)
            st.metric(label="RI (Índice Aleatório) para $n={}$".format(n_vars), value=f"{ri_value:.4f}")
            
            # Formatação CR
            cr_display = f"{CR:.4f}"
            st.metric(label="CR (Razão de Consistência)", value=f"{CR:.4f}")

            if CR < 0.1:
                st.success("Matriz consistente! Seus julgamentos são lógicos.")
                st.markdown(f'<p style="font-size:18px; color:green; font-weight: bold;">CR ({CR:.4f}) < 0.1</p>', unsafe_allow_html=True)
            else:
                st.warning("Matriz inconsistente — revise seus julgamentos!")
                st.markdown(f'<p style="font-size:18px; color:orange; font-weight: bold;">CR ({CR:.4f}) ≥ 0.1</p>', unsafe_allow_html=True)
                
        with col2:
            st.subheader("Pesos dos Critérios") 
            
            df_weights = pd.DataFrame(weights * 100, columns=['Peso (%)'])
            df_weights = df_weights.sort_values(by='Peso (%)', ascending=False)
            
            def classify_weight(peso):
                if peso >= 30: return "🟢 Muito Alta"
                elif peso >= 20: return "🟡 Alta"
                elif peso >= 10: return "🔵 Média"
                else: return "🔴 Baixa"
            
            df_weights['Classificação'] = df_weights['Peso (%)'].apply(classify_weight)
            
            st.dataframe(
                df_weights.style.format(
                    {'Peso (%)': '{:.2f}%'}
                ).set_properties(**{'font-weight': 'bold'}, subset=['Classificação']), 
                use_container_width=True
            )
            
            st.subheader("Resumo da Análise Final")
            if not df_weights.empty:
                st.info(f"""
                ## **Resumo Rápido**
                * **Ranking:** O critério mais importante é **{df_weights.index[0]}** com **{df_weights.iloc[0, 0]:.2f}%** do peso total.
                * **Consistência:** A matriz apresenta uma Razão de Consistência (CR) de **{CR:.4f}**.
                """)

        # --- Opção de Exportação CSV ---
        st.markdown("### Exportar Resultados")
        
        indices_export = {
            'lambda_max': lambda_max,
            'CI': CI,
            'CR': CR,
            'weights': weights
        }
        
        csv_output = to_csv_with_comma_decimal(df_weights, indices_export)
        
        st.download_button(
            label="Exportar Resultados (CSV com Vírgula Decimal)",
            data=csv_output,
            file_name=f"ahp_resultados_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )