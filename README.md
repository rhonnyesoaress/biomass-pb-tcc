# 🌳 Biomassa aérea da Paraíba com aprendizado de máquina

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-189FDD)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/status-TCC%20conclu%C3%ADdo-2ea44f)

Classificação espaço-temporal de mudanças na biomassa aérea (AGB) dos **223 municípios da Paraíba**: para cada município, o modelo prevê se a biomassa terá **Perda**, **Estabilidade** ou **Ganho** no ano seguinte.

> Trabalho de Conclusão de Curso — Centro de Informática, Universidade Federal da Paraíba (UFPB), desenvolvido no contexto do projeto BIOINOVA.
> **Autor:** Rhonnye Wendell Lourenço Soares Martins · **Orientadora:** Profª Drª Thaís Gaudêncio do Rêgo

---

## 📌 Resultado principal

| Modelo | Variáveis | Limiar | Acurácia balanceada | F1 macro | Recall de Perda |
|---|---|---|---|---|---|
| **XGBoost** | Biomassa | 5% | **0,659** | 0,569 | 79% |

Treino nos intervalos de 2015–16 a 2019–20 e teste em 2020–21. Com três classes, a acurácia balanceada ao acaso é 0,333. Os conjuntos sem variáveis de biomassa ficaram próximos desse valor, e, nos três limiares, o melhor modelo com todas as variáveis não superou o melhor modelo só com biomassa.

---

## 🚀 Como executar

Os notebooks foram feitos para o **Google Colab**. Execute na ordem:

| # | Notebook | O que faz | Abrir |
|---|---|---|---|
| 1 | `TCC_dados.ipynb` | Limpeza, junção das bases e criação do alvo nos três limiares | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rhonnyesoaress/biomass-pb-tcc/blob/main/notebooks/TCC_dados.ipynb) |
| 2 | `TCC_treinamento_principal.ipynb` | Experimentos com limiar de 5% e modelo final | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rhonnyesoaress/biomass-pb-tcc/blob/main/notebooks/TCC_treinamento_principal.ipynb) |
| 3 | `TCC_treinamento_sensivel.ipynb` | Experimentos com limiar de 2,5% | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rhonnyesoaress/biomass-pb-tcc/blob/main/notebooks/TCC_treinamento_sensivel.ipynb) |
| 4 | `TCC_treinamento_conservador.ipynb` | Experimentos com limiar de 10% (com subamostragem) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rhonnyesoaress/biomass-pb-tcc/blob/main/notebooks/TCC_treinamento_conservador.ipynb) |

1. No notebook de dados, envie para a sessão do Colab os arquivos de `dados/brutos/`. Ele gera `df_principal.csv`, `df_sensivel.csv` e `df_conservador.csv`.
2. Nos notebooks de treino, envie o CSV correspondente de `dados/processados/`.
3. Cada notebook de treino gera, para o seu limiar, o arquivo de predições, a tabela de métricas e as matrizes de confusão (ver [Resultados e reprodutibilidade](#-resultados-e-reprodutibilidade)).

<details>
<summary><b>Executar localmente</b></summary>

```bash
git clone https://github.com/rhonnyesoaress/biomass-pb-tcc.git
cd biomass-pb-tcc
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Fora do Colab, ajuste os caminhos dos `read_csv` (por exemplo, `'../dados/processados/df_principal.csv'`) e remova as chamadas a `google.colab.files.download`.
</details>

---

## 📁 Estrutura

```
.
├── dados/
│   ├── brutos/          # tabelas extraídas de cada fonte (tabela_*.csv)
│   └── processados/     # df_principal.csv (5%) · df_sensivel.csv (2,5%) · df_conservador.csv (10%)
├── notebooks/           # TCC_dados · TCC_treinamento_principal · TCC_treinamento_sensivel · TCC_treinamento_conservador
├── resultados/          # predicoes_*.csv · tabela_*.csv · matriz_*.png (um conjunto por limiar)
├── requirements.txt
└── README.md
```

---

## 🛰️ Dados

Base anual por município, de 2015 a 2021. As variáveis ambientais foram extraídas no Google Earth Engine, exportadas a 1 km (EPSG:4674) e agregadas por município e ano com a malha municipal do IBGE de 2022.

| Grupo | Variáveis | Fonte | Resolução |
|---|---|---|---|
| Biomassa | `agb_inicio`, `max_agb`, `soma_agb`, `desvio_hist` | ESA CCI Biomass v6.0 | ≈ 100 m |
| Vegetação | NDVI e EVI (média, mín., máx.), mediana anual | Landsat 8 C2 L2 | 30 m (agregado a 1 km) |
| Precipitação | soma anual, média, mín., máx. | CHIRPS Daily | ≈ 5,5 km (exportado a 1 km) |
| Temperatura | LST diurna (média, mín., máx.) | MODIS MOD11A2 v061 | 1 km |
| Relevo | declividade em graus (média, máx., soma) | SRTM | *a confirmar* |
| Economia | PIB total e componentes (R$ mil, preços correntes) | IBGE/SIDRA, tabela 5938 | Município |

<details>
<summary><b>Variável alvo e desvio histórico</b></summary>

**Taxa anual** (usada só para definir a classe; não entra no modelo):

```
taxa_anual(m, t) = AGB(m, t+1) / AGB(m, t) − 1
```

| Classe | Regra |
|---|---|
| Perda | `taxa_anual < −L` |
| Estabilidade | `−L ≤ taxa_anual ≤ L` |
| Ganho | `taxa_anual > L` |

Limiares testados: **2,5%** (sensível), **5%** (principal) e **10%** (conservador).

| Limiar | Perda | Estabilidade | Ganho |
|---|---|---|---|
| 2,5% | 437 (33%) | 427 (32%) | 474 (35%) |
| 5% | 286 (21%) | 742 (55%) | 310 (23%) |
| 10% | 134 (10%) | 1.081 (81%) | 123 (9%) |

**Desvio histórico** (usa só informação disponível até o ano *t*):

```
desvio_hist(m, t) = AGB(m, t) / média[AGB(m, k), para k < t] − 1
```

A média inclui 2010 e os anos a partir de 2015.
</details>

<details>
<summary><b>Recortes da série</b></summary>

- **2021–22 excluído:** os valores de 2022 não são comparáveis aos anos anteriores. Eles coincidem com os de um mapa preliminar que combina o ESA CCI de 2021 com o MapBiomas 2023 e valores de campo, e a soma da biomassa quase dobra em vários municípios.
- **2025 excluído:** repetia os valores de 2022.
- As tabelas de emissões de gases de efeito estufa e de cobertura vegetal não entram no modelo.
</details>

---

## 🧪 Experimentos

**105 configurações** = 7 grupos de variáveis × 3 limiares × 5 combinações de modelo e pré-processamento, avaliadas em janela expansiva (testes de 2016–17 a 2020–21).

- **Grupos:** Biomassa · Biomassa + Econômicas · Biomassa + Ambientais · Todas as variáveis · Ambientais · Ambientais + Econômicas · Econômicas
- **Modelos:** Regressão Logística, Random Forest e XGBoost
- **Pré-processamento:** com normalização (`log1p` no PIB + `StandardScaler`, ajustado só no treino) e sem normalização. A Regressão Logística só foi avaliada com normalização, porque não converge sem ela. No Random Forest e no XGBoost, a diferença entre as duas versões foi de no máximo 0,013 de acurácia balanceada.
- **Balanceamento:** pesos de classe (2,5% e 5%) e subamostragem aleatória até o tamanho da menor classe (10%)
- **Métricas:** acurácia balanceada (critério de escolha, com o recall de Perda como desempate) e F1 macro

<details>
<summary><b>Hiperparâmetros</b></summary>

| Modelo | Parâmetros |
|---|---|
| Regressão Logística | `max_iter=1000`, `class_weight='balanced'` |
| Random Forest | `n_estimators=500`, `class_weight='balanced'`, `random_state=42` |
| XGBoost | `n_estimators=500`, `learning_rate=0.05`, `max_depth=2`, `random_state=42`, pesos via `sample_weight` |

Todos os modelos e a subamostragem usam `random_state=42`.
</details>

---

## 📊 Resultados e reprodutibilidade

Cada notebook de treino grava **todas as predições de teste** em um único arquivo e calcula a tabela e as matrizes de confusão a partir dele, sem treinar os modelos de novo:

| Arquivo | Conteúdo |
|---|---|
| `predicoes_<limiar>.csv` | uma linha por município, intervalo de teste, grupo e modelo (39.025 linhas por limiar) |
| `tabela_<limiar>.csv` | acurácia balanceada e F1 macro por grupo, modelo e intervalo |
| `matriz_<limiar>_<grupo>.png` | matriz de confusão do melhor intervalo de cada modelo |

`<limiar>` é `5pct`, `2.5pct` ou `10pct`. Duas conferências interrompem a execução se algo não bater:

- a tabela recalculada a partir do arquivo de predições é igual à impressa durante o treino;
- em cada matriz, a média dos recalls é igual à acurácia balanceada da tabela.

---

## ⚠️ Limitações

- Teste final em um único intervalo (2020–21), usado também para comparar as configurações; o resultado tende a ser otimista.
- Os municípios do teste também aparecem no treino, em anos anteriores.
- Rótulos derivados de estimativas de satélite, sujeitas a incerteza; variações pequenas podem mudar de classe conforme o limiar.
- O limiar de 10% usa subamostragem, e os de 2,5% e 5% usam pesos de classe, então os resultados não são diretamente comparáveis entre esses grupos.
- A agregação por município pode ocultar mudanças localizadas.
- PIB em preços correntes, sem correção da inflação.
- Versões diferentes do scikit-learn podem alterar levemente os resultados do Random Forest.

---

## 📚 Como citar

```bibtex
@misc{martins2026biomassa,
  author = {Martins, Rhonnye Wendell Lourenço Soares},
  title  = {Classificação espaço-temporal de mudanças na biomassa aérea da Paraíba por meio de aprendizado de máquina},
  year   = {2026},
  note   = {Trabalho de Conclusão de Curso, Centro de Informática, Universidade Federal da Paraíba},
  url    = {https://github.com/rhonnyesoaress/biomass-pb-tcc}
}
```

<details>
<summary><b>Referências dos dados</b></summary>

- Santoro, M.; Cartus, O. *ESA Biomass Climate Change Initiative (Biomass_cci): global datasets of forest above-ground biomass*, v6.0. NERC EDS CEDA, 2025. DOI: [10.5285/95913ffb6467447ca72c4e9d8cf30501](https://doi.org/10.5285/95913ffb6467447ca72c4e9d8cf30501)
- Funk, C. et al. The climate hazards infrared precipitation with stations. *Scientific Data*, 2, 150066, 2015. DOI: [10.1038/sdata.2015.66](https://doi.org/10.1038/sdata.2015.66)
- Wan, Z.; Hook, S.; Hulley, G. *MODIS/Terra LST/Emissivity 8-Day L3 Global 1km SIN Grid V061*. NASA LP DAAC, 2021. DOI: [10.5067/MODIS/MOD11A2.061](https://doi.org/10.5067/MODIS/MOD11A2.061)
- U.S. Geological Survey. *Landsat 8-9 OLI/TIRS Collection 2 Level-2*. DOI: [10.5066/P9OGBGM6](https://doi.org/10.5066/P9OGBGM6)
- IBGE. *Produto Interno Bruto dos Municípios*, tabela 5938. [SIDRA](https://sidra.ibge.gov.br/tabela/5938)
- Gorelick, N. et al. Google Earth Engine. *Remote Sensing of Environment*, 202, 18–27, 2017. DOI: [10.1016/j.rse.2017.06.031](https://doi.org/10.1016/j.rse.2017.06.031)
</details>