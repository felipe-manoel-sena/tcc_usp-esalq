
# Pacotes

from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
from scipy.optimize import curve_fit
from scipy.stats import norm
from statstests.process import stepwise
from scipy.stats import boxcox
from statstests.tests import shapiro_francia
from scipy import interpolate
import pingouin as pg
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import networkx as nx
import webbrowser
from statsmodels.stats.anova import anova_lm
from scipy import stats  # utilizado na definição da função 'breusch_pagan_test'
from scipy.stats import norm  # para plotagem da curva normal
from scipy.stats import boxcox  # transformação de Box-Cox
from statstests.tests import shapiro_francia  # teste de Shapiro-Francia
from statstests.process import stepwise  # procedimento Stepwise
import emojis  # inserção de emojis em gráficos
import pingouin as pg  # outro modo para obtenção de matrizes de correlações
from playsound import playsound  # reprodução de sons
from sklearn.preprocessing import LabelEncoder  # transformação de dados
from statsmodels.iolib.summary2 import summary_col  # comparação entre modelos
import statsmodels.api as sm  # estimação de modelos
from scipy.stats import pearsonr  # correlações de Pearson
import plotly.graph_objects as go  # gráficos 3D
import matplotlib.pyplot as plt  # visualização gráfica
import seaborn as sns  # visualização gráfica
import numpy as np  # operações matemáticas
import pandas as pd  # manipulação de dados em formato de dataframe
!pip install pandas
!pip install numpy
!pip install - U seaborn
!pip install matplotlib
!pip install plotly
!pip install scipy
!pip install statsmodels
!pip install scikit-learn
!pip install playsound
!pip install pingouin
!pip install emojis
!pip install statstests

# Importação dos pacotes


# %%

# Estatísticas univariadas
var_info = round(var_preditoras.describe(), 2)

# %% Gráfico de dispersão com o ajuste linear (fitted values de um modelo
# de regressão) que se adequa às observações: função 'regplot' do pacote 'seaborn'

plt.figure(figsize=(15, 10))
sns.regplot(data=var_preditoras, x='rec_areia', y='silica', marker='o', ci=False,
            scatter_kws={"color": 'navy', 'alpha': 0.9, 's': 220},
            line_kws={"color": 'grey', 'linewidth': 5})
plt.title('Valores Reais e Fitted Values (Modelo de Regressão)', fontsize=30)
plt.xlabel('Rec Areia', fontsize=24)
plt.ylabel('% Silica', fontsize=24)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.xlim(0, 0.15)
plt.ylim(2, 5)
plt.legend(['Valores Reais', 'Fitted Values'], fontsize=24, loc='upper left')
plt.show()


# %% Estimação do modelo de regressão linear simples

# Estimação do modelo
modelo = sm.OLS.from_formula('silica ~ rec_areia', var_preditoras).fit()
# Observação dos parâmetros resultantes da estimação
modelo.summary()

# %% Salvando fitted values (variável yhat) e residuals (variável erro)
# no dataset

var_preditoras['yhat'] = modelo.fittedvalues
var_preditoras['erro'] = modelo.resid
var_preditoras

# %% Gráfico visualizar o conceito de R²

plt.figure(figsize=(15, 10))
y = var_preditoras['silica']
yhat = var_preditoras['yhat']
x = var_preditoras['rec_areia']
mean = np.full(x.shape[0], y.mean(), dtype=int)

for i in range(len(x)-1):
    plt.plot(x, yhat, color='grey', linewidth=7)
    plt.plot([x[i], x[i]], [yhat[i], mean[i]],
             '--', color='darkorchid', linewidth=5)
    plt.plot([x[i], x[i]], [yhat[i], y[i]], ':',
             color='limegreen', linewidth=5)
    plt.scatter(x, y, color='navy', s=220, alpha=0.2)
    plt.axhline(y=y.mean(), color='silver', linestyle='-', linewidth=4)
    plt.title('R²: ' + str(round(modelo.rsquared, 4)), fontsize=30)
    plt.xlabel('Rec_Areia', fontsize=24)
    plt.ylabel('Silica', fontsize=24)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.xlim(0, 0.13)
    plt.ylim(2, 5)
    plt.legend(['Fitted Values', 'Ychapéu - Ymédio', 'Erro = Y - Ychapéu'],
               fontsize=22, loc='upper left')
plt.show()


# %%Comparando os parâmetros do modelo inicial (objeto 'modelo')
# com o 'modelo_silica_mult' pela função 'summary_col' do pacote
# 'statsmodels.iolib.summary2'

summary_col([modelo, modelo_silica_mult])

# Outro modo mais completo também pela função 'summary_col'
summary_col([modelo, modelo_silica_mult],
            model_names=["MODELO SIMPLES", "MODELO MULTIPLO"],
            stars=True,
            info_dict={
                'N': lambda x: "{0:d}".format(int(x.nobs))
})


# %% Múltiplos para TCC
var_preditoras.info()

# Estatísticas univariadas
var_preditoras.describe()


# %%:
#############################################################################
#                         REGRESSÃO LINEAR MÚLTIPLA                         #
#############################################################################

# Gráfico 3D com scatter gerado em HTML e aberto no browser
# (figura 'EXEMPLO2_scatter3D.html' salva na pasta do curso)

trace = go.Scatter3d(
    x=var_preditoras['silica'],
    y=var_preditoras['rec_areia'],
    z=var_preditoras['finos'],
    mode='markers',
    marker={
        'size': 10,
        'color': 'darkorchid',
        'opacity': 0.7,
    },
)

layout = go.Layout(
    margin={'l': 0, 'r': 0, 'b': 0, 't': 0},
    width=800,
    height=800,
    plot_bgcolor='white',
    scene=dict(
        xaxis=dict(
            gridcolor='rgb(200, 200, 200)',
            backgroundcolor='whitesmoke'
        ),
        yaxis=dict(
            gridcolor='rgb(200, 200, 200)',
            backgroundcolor='whitesmoke'
        ),
        zaxis=dict(
            gridcolor='rgb(200, 200, 200)',
            backgroundcolor='whitesmoke'
        )
    )
)

data = [trace]

plot_figure = go.Figure(data=data, layout=layout)
plot_figure.update_layout(scene=dict(
    xaxis_title='silica',
    yaxis_title='rec_areia',
    zaxis_title='finos'
))

plot_figure.write_html('EXEMPLO2_scatter3D.html')


webbrowser.open('EXEMPLO2_scatter3D.html')

# %% Matriz de correlações

correlation_matrix = var_preditoras.iloc[:, 1:11].corr()
correlation_matrix

# Mapa de calor com as correlações entre todas as variáveis quantitativas
plt.figure(figsize=(15, 10))
heatmap = sns.heatmap(correlation_matrix, annot=True, fmt=".4f",
                      cmap=plt.cm.viridis_r,
                      annot_kws={'size': 15}, vmin=-1, vmax=1)
heatmap.set_xticklabels(heatmap.get_xticklabels(), fontsize=17)
heatmap.set_yticklabels(heatmap.get_yticklabels(), fontsize=17)
cbar = heatmap.collections[0].colorbar
cbar.ax.tick_params(labelsize=4)
plt.show()


# %%diagrama que mostra a inter-relação entre as
# variáveis e a magnitude das correlações entre elas


# Criação de um grafo direcionado
G = nx.DiGraph()

# Adição das variáveis como nós do grafo
for variable in correlation_matrix.columns:
    G.add_node(variable)

# Adição das arestas com espessuras proporcionais às correlações
for i, variable1 in enumerate(correlation_matrix.columns):
    for j, variable2 in enumerate(correlation_matrix.columns):
        if i != j:
            correlation = correlation_matrix.iloc[i, j]
            if abs(correlation) > 0:
                G.add_edge(variable1, variable2, weight=correlation)

# Obtenção da lista de correlações das arestas
correlations = [d["weight"] for _, _, d in G.edges(data=True)]

# Definição da dimensão dos nós
node_size = 2700

# Definição da cor dos nós
node_color = 'black'

# Definição da escala de cores das retas (correspondência com as correlações)
cmap = plt.colormaps.get_cmap('coolwarm_r')

# Criação de uma lista de espessuras das arestas proporcional às correlações
edge_widths = [abs(d["weight"]) * 25 for _, _, d in G.edges(data=True)]

# Criação do layout do grafo com maior distância entre os nós
pos = nx.spring_layout(G, k=0.75)  # k para controlar a distância entre os nós

# Desenho dos nós e das arestas com base nas correlações e espessuras
nx.draw_networkx_nodes(G, pos, node_size=node_size, node_color=node_color)
nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color=correlations,
                       edge_cmap=cmap, alpha=0.7)

# Adição dos rótulos dos nós
labels = {node: node for node in G.nodes}
nx.draw_networkx_labels(G, pos, labels, font_size=10, font_color='white')

# Ajuste dos limites dos eixos
ax = plt.gca()
ax.margins(0.1)
plt.axis("off")

# Criação da legenda com a escala de cores definida
smp = cm.ScalarMappable(cmap=cmap)
smp.set_array([min(correlations), max(correlations)])
cbar = plt.colorbar(smp, ax=ax, label='Correlação')

# Exibição do gráfico
plt.show()

#%% Matriz de correlações mais elaborada, com uso da função 'rcorr' do
# pacote 'pingouin'


correlation_matrix2 = pg.rcorr(var_preditoras, method='pearson',
                               upper='pval', decimals=6,
                               pval_stars={0.01: '***',
                                           0.05: '**',
                                           0.10: '*'})
correlation_matrix2

#%%Gráfico com distribuições das variáveis, scatters, valores das
# correlações e respectivas significâncias estatísticas


def corrfunc(x, y, **kws):
    (r, p) = pearsonr(x, y)
    ax = plt.gca()
    ax.annotate("r = {:.3f}".format(r),
                xy=(.30, .9), xycoords=ax.transAxes, fontsize=14)
    ax.annotate("p = {:.3f}".format(p),
                xy=(.30, .8), xycoords=ax.transAxes, fontsize=14)


# Configuração do gráfico
sns.set(style="whitegrid", palette="viridis")

plt.figure(figsize=(20, 10))
graph = sns.pairplot(var_preditoras, diag_kind="kde", plot_kws={"color": "darkorchid"},
                     height=2.5, aspect=1.7)
graph.map(corrfunc)
for ax in graph.axes.flat:
    ax.set_xlabel(ax.get_xlabel(), fontsize=14)
    ax.set_ylabel(ax.get_ylabel(), fontsize=14)
plt.show()

#%% Estimação de um modelo de regressão múltipla'

# Estimando o modelo de regressão múltipla por OLS
modelo_silica_mult = sm.OLS.from_formula(
    "silica ~ rec_areia + finos", var_preditoras).fit()

# Parâmetros do 'modelo_paises'
modelo_silica_mult.summary()

# Cálculo do R² ajustado (slide 31 da apostila)
r2_ajust = 1-((len(var_preditoras.index)-1)/(len(var_preditoras.index) -
                                             modelo_silica_mult.params.count())) *\
    (1-modelo_silica_mult.rsquared)
r2_ajust  # modo direto: modelo_paises.rsquared_adj

# Salvando os fitted values na base de dados

var_preditoras['cpifit'] = modelo_silica_mult.fittedvalues
var_preditoras


#############################################################################
#            REGRESSÃO NÃO LINEAR E TRANSFORMAÇÃO DE BOX-COX                #
#############################################################################


plt.figure(figsize=(15, 10))
sns.scatterplot(x="finos", y="silica", data=var_preditoras, color='blue',
                s=300, label='Valores Reais', alpha=0.7)
plt.title('Dispersão dos dados', fontsize=20)
plt.xlabel('Finos (t)', fontsize=17)
plt.ylabel('% de Si02', fontsize=17)
plt.legend(loc='lower right', fontsize=17)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.show()


#%%Estimação de um modelo OLS linear
modelo_linear = sm.OLS.from_formula('silica ~ rec_areia', var_preditoras).fit()

# Parâmetros do 'modelo_linear'
modelo_linear.summary()

# In[4.5]: Gráfico de dispersão com ajustes (fits) linear e não linear
# com argumento 'lowess=True' (locally weighted scatterplot smoothing)

plt.figure(figsize=(15, 10))
sns.scatterplot(x="finos", y="silica", data=var_preditoras, color='grey',
                s=300, label='Valores Reais', alpha=0.7)
sns.regplot(x="finos", y="silica", data=var_preditoras, lowess=True,
            color='darkviolet', ci=False, scatter=False, label='Ajuste Não Linear',
            line_kws={'linewidth': 2.5})
sns.regplot(x="finos", y="silica", data=var_preditoras,
            color='darkorange', ci=False, scatter=False, label='OLS Linear',
            line_kws={'linewidth': 2.5})
plt.title('Dispersão dos dados e ajustes linear e não linear', fontsize=20)
plt.xlabel('rec_areia', fontsize=17)
plt.ylabel('% de SiO2', fontsize=17)
plt.legend(loc='lower right', fontsize=17)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.show()

# In[4.6]: Teste de verificação da aderência dos resíduos à normalidade

# Teste de Shapiro-Wilk (n < 30)
# from scipy.stats import shapiro
# shapiro(modelo_linear.resid)

# Teste de Shapiro-Francia (n >= 30)
# Carregamento da função 'shapiro_francia' do pacote 'statstests.tests'
# Autores do pacote: Luiz Paulo Fávero e Helder Prado Santos
# https://stats-tests.github.io/statstests/


# Teste de Shapiro-Francia: interpretação
teste_sf = shapiro_francia(modelo_linear.resid)  # criação do objeto 'teste_sf'
teste_sf = teste_sf.items()  # retorna o grupo de pares de valores-chave no dicionário
# definição dos elementos da lista (tupla)
method, statistics_W, statistics_z, p = teste_sf
print('Statistics W=%.5f, p-value=%.6f' % (statistics_W[1], p[1]))
alpha = 0.05  # nível de significância
if p[1] > alpha:
    print('Não se rejeita H0 - Distribuição aderente à normalidade')
else:
    print('Rejeita-se H0 - Distribuição não aderente à normalidade')




#############################################################################
#                        REGRESSÃO NÃO LINEAR MÚLTIPLA                      #
#############################################################################

correlation_matrix = var_preditoras.iloc[:, 1:12].corr()
correlation_matrix

# Mapa de calor com as correlações entre todas as variáveis quantitativas
plt.figure(figsize=(15, 10))
heatmap = sns.heatmap(correlation_matrix, annot=True, fmt=".4f",
                      cmap=plt.cm.viridis_r,
                      annot_kws={'size': 25}, vmin=-1, vmax=1)
heatmap.set_xticklabels(heatmap.get_xticklabels(), fontsize=15)
heatmap.set_yticklabels(heatmap.get_yticklabels(), fontsize=15)
cbar = heatmap.collections[0].colorbar
cbar.ax.tick_params(labelsize=17)
plt.show()

# Matriz de correlações
# Maneira mais elaborada pela função 'rcorr' do pacote 'pingouin'


correlation_matrix2 = pg.rcorr(var_preditoras, method='pearson',
                               upper='pval', decimals=4,
                               pval_stars={0.01: '***',
                                           0.05: '**',
                                           0.10: '*'})
correlation_matrix2


#%%Estimando o Modelo de Regressão Múltipla
modelo_silica_test = sm.OLS.from_formula('silica ~ rec_areia + taxa + areia +\
                                      finos + grav + pre_con + df_usina +\
                                          df_moagem', var_preditoras).fit()

# Parâmetros do modelo
modelo_silica_test.summary()

# Procedimento Stepwise

# Carregamento da função 'stepwise' do pacote 'statstests.process'
# Autores do pacote: Luiz Paulo Fávero e Helder Prado Santos
# https://stats-tests.github.io/statstests/


# Estimação do modelo por meio do procedimento Stepwise
modelo_step_silica = stepwise(modelo_silica_test, pvalue_limit=0.07)

# In[5.7]: Teste de verificação da aderência dos resíduos à normalidade

# Teste de Shapiro-Wilk (n < 30)
# from scipy.stats import shapiro
# shapiro(modelo_step_empresas.resid)

# Teste de Shapiro-Francia (n >= 30)
# Carregamento da função 'shapiro_francia' do pacote 'statstests.tests'
# Autores do pacote: Luiz Paulo Fávero e Helder Prado Santos
# https://stats-tests.github.io/statstests/


# Teste de Shapiro-Francia: interpretação
# criação do objeto 'teste_sf'
teste_sf = shapiro_francia(modelo_step_silica.resid)
teste_sf = teste_sf.items()  # retorna o grupo de pares de valores-chave no dicionário
# definição dos elementos da lista (tupla)
method, statistics_W, statistics_z, p = teste_sf
print('Statistics W=%.5f, p-value=%.6f' % (statistics_W[1], p[1]))
alpha = 0.07  # nível de significância
if p[1] > alpha:
    print('Não se rejeita H0 - Distribuição aderente à normalidade')
else:
    print('Rejeita-se H0 - Distribuição não aderente à normalidade')


# Calcula os valores de ajuste da distribuição normal
(mu, sigma) = norm.fit(modelo_step_silica.resid)

plt.figure(figsize=(15, 10))
sns.histplot(modelo_step_silica.resid, bins=20, kde=True, stat="density",
             color='darkorange', alpha=0.4)
plt.xlim(-5, 5)
x = np.linspace(-20, 20, 100)
p = norm.pdf(x, mu, sigma)
plt.plot(x, p, 'k', linewidth=2)
plt.xlabel('Resíduos do Modelo Linear', fontsize=20)
plt.ylabel('Frequência', fontsize=20)
plt.xticks(fontsize=17)
plt.yticks(fontsize=17)
plt.show()

#%% Transformação de Box-Cox

# Para o cálculo do lambda de Box-Cox

# 'yast' é uma variável que traz os valores transformados (Y*)
# 'lmbda' é o lambda de Box-Cox
yast, lmbda = boxcox(var_preditoras['silica'])

print("Lambda: ", lmbda)

#Inserindo o lambda de Box-Cox no dataset para a estimação de um
# novo modelo

var_preditoras['bc_silica'] = yast
var_preditoras


#%% Estimando um novo modelo múltiplo com variável dependente
# transformada por Box-Cox

modelo_bc = sm.OLS.from_formula('bc_silica ~ rec_areia + taxa + areia +\
                                      finos + grav + pre_con + df_usina +\
                                          df_moagem', var_preditoras).fit()

# Parâmetros do 'modelo_bc'
modelo_bc.summary()

# procedimento Stepwise no 'modelo_bc"

modelo_step_silica_bc = stepwise(modelo_bc, pvalue_limit=0.07)

#%% Verificando a normalidade dos resíduos do 'modelo_step_silica_bc'

# Teste de Shapiro-Francia: interpretação
# criação do objeto 'teste_sf'
teste_sf = shapiro_francia(modelo_step_silica_bc.resid)
teste_sf = teste_sf.items()  # retorna o grupo de pares de valores-chave no dicionário
# definição dos elementos da lista (tupla)
method, statistics_W, statistics_z, p = teste_sf
print('Statistics W=%.5f, p-value=%.6f' % (statistics_W[1], p[1]))
alpha = 0.07  # nível de significância
if p[1] > alpha:
    print('Não se rejeita H0 - Distribuição aderente à normalidade')
else:
    print('Rejeita-se H0 - Distribuição não aderente à normalidade')

# %% Plotando os novos resíduos do modelo
# acrescentando uma curva normal teórica para comparação entre as distribuições

# Calcula os valores de ajuste da distribuição normal
(mu, sigma) = norm.fit(modelo_step_silica_bc.resid)

# Gráfico propriamente dito
plt.figure(figsize=(15, 10))
sns.histplot(modelo_step_silica_bc.resid, bins=20, kde=True, stat="density",
             color='indigo', alpha=0.4)
plt.xlim(-0.5, 0.5)
x = np.linspace(-0.5, 0.5, 100)
p = norm.pdf(x, mu, sigma)
plt.plot(x, p, 'k', linewidth=2)
plt.xlabel('Resíduos do Modelo Box-Cox', fontsize=20)
plt.ylabel('Frequência', fontsize=20)
plt.xticks(fontsize=17)
plt.yticks(fontsize=17)
plt.show()

# %% Resumo dos dois modelos obtidos pelo procedimento Stepwise
# (linear e com Box-Cox)

summary_col([modelo_step_silica, modelo_step_silica_bc],
            model_names=["STEPWISE", "STEPWISE BOX-COX"],
            stars=True,
            info_dict={
                'N': lambda x: "{0:d}".format(int(x.nobs))
})


modelo_step_silica_bc.predict(pd.DataFrame({'const': [1],
                                            'areia': [57],
                                            'finos': [267]}))



# Salvando os fitted values de 'modelo_step_silica' e
# 'modelo_step_silica_bc'

var_preditoras['yhat_step_silica'] = modelo_step_silica.fittedvalues
var_preditoras['yhat_step_silica_bc'] = (modelo_step_silica_bc.fittedvalues
                                         * lmbda + 1) ** (1 / lmbda)

# Visualizando os dois fitted values dos modelos no dataset
var_preditoras[['silica', 'yhat_step_silica', 'yhat_step_silica_bc']]

# Ajustes dos modelos: valores previstos (fitted values) X valores reais


def objective(x, a, b, c, d, e, f):
    return (a * x) + (b * x**2) + (c * x**3) + (d * x**4) + (e * x**5) + f


xdata = var_preditoras['silica']
ydata_linear = var_preditoras['yhat_step_silica']
ydata_bc = var_preditoras['yhat_step_silica_bc']

plt.figure(figsize=(17, 10))

popt, _ = curve_fit(objective, xdata, ydata_linear)
a, b, c, d, e, f = popt
x_line = np.arange(min(xdata), max(xdata), 1)
y_line = objective(x_line, a, b, c, d, e, f)
plt.plot(x_line, y_line, '--', color='darkorange', linewidth=3)

popt, _ = curve_fit(objective, xdata, ydata_bc)
a, b, c, d, e, f = popt
x_line = np.arange(min(xdata), max(xdata), 1)
y_line = objective(x_line, a, b, c, d, e, f)
plt.plot(x_line, y_line, '--', color='indigo', linewidth=3)

plt.plot(xdata, xdata, color='gray', linestyle='-')
plt.scatter(xdata, ydata_linear, alpha=0.5, s=150, color='darkorange')
plt.scatter(xdata, ydata_bc, alpha=0.5, s=150, color='indigo')
plt.title('Dispersão e Fitted Values dos Modelos Linear e Box-Cox',
          fontsize=20)
plt.xlabel('Valores Reais de Retorno', fontsize=17)
plt.ylabel('Fitted Values', fontsize=17)
plt.legend(['Stepwise', 'Stepwise com Box-Cox', '45º graus'], fontsize=18)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.show()


#############################################################################
#        DIAGNÓSTICO DE HETEROCEDASTICIDADE EM MODELOS DE REGRESSÃO         #
#############################################################################


# Estimação do modelo de regressão e diagnóstico de heterocedasticidade

# Estimando o modelo
modelo_het_bc = sm.OLS.from_formula(
    'bc_silica ~ areia + finos', var_preditoras).fit()

# Parâmetros do 'modelo_saeb'
modelo_het_bc.summary()
#%% Adicionando fitted values e resíduos do 'modelo_saeb' no
# dataset var_preditoras

var_preditoras['fitted'] = modelo_het_bc.fittedvalues
var_preditoras['residuos'] = modelo_het_bc.resid
var_preditoras

# %% Gráfico que relaciona resíduos e fitted values do 'modelo_saeb'

plt.figure(figsize=(15, 10))
sns.regplot(x='fitted', y='residuos', data=var_preditoras,
            marker='o', fit_reg=False,
            scatter_kws={"color": 'red', 'alpha': 0.2, 's': 150})
plt.title('Gráfico de Dispersão entre Resíduos e Fitted Values', fontsize=22)
plt.xlabel('Fitted Values do Modelo', fontsize=20)
plt.ylabel('Resíduos do Modelo', fontsize=20)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.show()

# %% Histograma dos resíduos do 'modelo_het_bc' com curva normal teórica
# para comparação das distribuições
# Kernel density estimation (KDE) - forma não-paramétrica para estimação da
# função densidade de probabilidade de determinada variável


# Calcula os valores de ajuste da distribuição normal
(mu, sigma) = norm.fit(modelo_het_bc.resid)

# Gráfico propriamente dito
plt.figure(figsize=(15, 10))
sns.histplot(modelo_het_bc.resid, bins=20, kde=True, stat="density",
             color='red', alpha=0.4)
plt.xlim(-1, 1)
x = np.linspace(-4, 4, 100)
p = norm.pdf(x, mu, sigma)
plt.plot(x, p, 'k', linewidth=2)
plt.xlabel('Resíduos do Modelo Linear', fontsize=20)
plt.ylabel('Frequência', fontsize=20)
plt.xticks(fontsize=17)
plt.yticks(fontsize=17)
plt.show()

# %% Função para o teste de Breusch-Pagan para a elaboração de diagnóstico
# de heterocedasticidade

# Criação da função 'breusch_pagan_test'


def breusch_pagan_test(modelo):

    df = pd.DataFrame({'yhat': modelo.fittedvalues,
                       'resid': modelo.resid})

    df['up'] = (np.square(df.resid)) / \
        np.sum(((np.square(df.resid))/df.shape[0]))

    modelo_aux = sm.OLS.from_formula('up ~ yhat', df).fit()

    anova_table = sm.stats.anova_lm(modelo_aux, typ=2)

    anova_table['sum_sq'] = anova_table['sum_sq']/2

    chisq = anova_table['sum_sq'].iloc[0]

    p_value = stats.chi2.pdf(chisq, 1)*2

    print(f"chisq: {chisq}")

    print(f"p-value: {p_value}")

    return chisq, p_value

# %% Teste de Breusch-Pagan propriamente dito


breusch_pagan_test(modelo_het_bc)
# Presença de heterocedasticidade -> omissão de variável(is) explicativa(s)
# relevante(s)

# H0 do teste: ausência de heterocedasticidade.
# H1 do teste: heterocedasticidade, ou seja, correlação entre resíduos e
# uma ou mais variáveis explicativas, o que indica omissão de variável relevante!

# Interpretação
teste_bp = breusch_pagan_test(modelo_het_bc)  # criação do objeto 'teste_bp'
chisq, p = teste_bp  # definição dos elementos contidos no objeto 'teste_bp'
alpha = 0.05  # nível de significância
if p > alpha:
    print('Não se rejeita H0 - Ausência de Heterocedasticidade')
else:
    print('Rejeita-se H0 - Existência de Heterocedasticidade')

