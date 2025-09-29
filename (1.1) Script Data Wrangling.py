# Data Wrangling

#%% Pacotes

!pip install pandas
!pip install numpy
!pip install matplotlib
!pip install seaborn
!pip install xlrd

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#%% banco de dados

dados_total = pd.read_excel('BD Silica.xls')

pd.set_option("display.max.columns", None)

print(dados_total)

# Somente os nomes das variáveis

dados_total.columns

dados_total.info()

#%% Alterando os nomes das variáveis

dados_total = pd.read_excel('BD Silica.xls')
dados_total = dados_total.rename(columns={'Turno':'turno',
                                          'Al. Pré Con.':'pre_con',
                                          'Gravilhão': 'grav',
                                          'Finos de ROM': 'finos',
                                          'Al. Real.': 'alim',
                                          'DF (Usina)': 'df_usina',
                                          'DF (Moagem)': 'df_moagem',
                                          'T.H': 'taxa',
                                          'Ar. Úmida': 'areia',
                                          'SiO2% A.U': 'silica'})
lista_vars = pd.Series(dados_total.columns)
var_preditoras = dados_total[['turno', 'pre_con', 'grav', 'finos', 'alim', 'df_usina', 'df_moagem', 'taxa',
                             'areia', 'silica' ]]

var_preditoras['rec_areia'] = round((var_preditoras['areia'] / var_preditoras ['alim']), 2)
var_preditoras['turno'] = var_preditoras['turno'].astype('category')
var_preditoras.info()
var_preditoras.fillna(0, inplace=True)

matriz_corr = var_preditoras[['df_moagem', 'taxa', 'areia', 'silica', 'rec_areia', 'grav', 'finos', 'pre_con', 'rec_areia']].corr()


# Matriz de correlações de Pearson

matriz_corr = var_preditoras[['df_moagem', 'taxa', 'areia', 'silica', 'rec_areia',
                              'grav', 'finos', 'pre_con']].corr()


# Gerando estatísticas descritivas

var_preditoras.describe()


