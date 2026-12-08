# BioAge-AI: Calculadora de Idade Biológica e Ageotypes Sistêmicos

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

O **BioAge-AI** é uma aplicação de Ciência de Dados e Bioinformática Clínica desenvolvida para estimar a **Idade Biológica (PhenoAge)** e classificar perfis de envelhecimento por sistemas orgânicos (**Ageotypes**) a partir de biomarcadores laboratoriais de rotina. O projeto utiliza dados epidemiológicos do **NHANES** (*National Health and Nutrition Examination Survey*) como referência populacional e oferece tanto uma interface web interativa quanto uma API REST para integração.

---

## Principais Funcionalidades

* **Padronização Automática de Unidades (`LabUnitStandardizer`):** Converte automaticamente resultados de exames laboratoriais entre unidades convencionais (ex.: mg/dL, g/dL, µg/dL) e o Sistema Internacional (SI - mmol/L, g/L, µmol/L), reduzindo erros de entrada clínica.
* **Cálculo de PhenoAge (`AgeotypeCalculator`):** Implementa o algoritmo de idade fenotípica baseado em 9 biomarcadores clínicos e idade cronológica (Levine et al.), calculando o diferencial de envelhecimento ($\Delta\text{Age} = \text{PhenoAge} - \text{Idade Cronológica}$).
* **Análise de Ageotypes por Sistema Orgânico:** Avalia e estratifica o risco e o ritmo de envelhecimento em quatro eixos fisiológicos principais:
  * **Metabólico** (glicemia de jejum, hemoglobina glicada/perfil metabólico)
  * **Imunológico / Inflamatório** (proteína C-reativa ultrassensível, contagem de leucócitos, linfócitos, VCM, RDW)
  * **Hepático** (albumina, fosfatase alcalina)
  * **Nefrótico / Renal** (creatinina sérica)
* **Arquitetura Dupla (UI + API):**
  * **Streamlit:** Painel visual interativo para inserção de exames, visualização de gráficos comparativos e geração de relatórios individuais.
  * **FastAPI:** Endpoints RESTful documentados via Swagger/OpenAPI para inferência automatizada e integração com outros sistemas.

---

## Biomarcadores Utilizados

| Biomarcador | Sistema Associado | Unidades Suportadas (Exemplos) |
| :--- | :--- | :--- |
| **Albumina** | Hepático | `g/dL`, `g/L` |
| **Creatinina** | Nefrótico | `mg/dL`, `µmol/L` |
| **Glicose (Jejum)** | Metabólico | `mg/dL`, `mmol/L` |
| **Proteína C-Reativa (PCR)** | Imunológico | `mg/dL`, `mg/L` |
| **Percentual de Linfócitos** | Imunológico | `%` |
| **Volume Corpuscular Médio (VCM)** | Hematológico / Imune | `fL` |
| **Amplitude de Distribuição dos Eritrócitos (RDW)** | Hematológico / Imune | `%` |
| **Fosfatase Alcalina (FA)** | Hepático | `U/L` |
| **Contagem de Leucócitos (WBC)** | Imunológico | `10³ células/µL`, `10⁹/L` |

---

## Estrutura do Repositório

```text
bioage-ai-nhanes/
├── app/
│   ├── api.py                 # Rotas e schemas da API FastAPI
│   └── streamlit_app.py       # Interface interativa em Streamlit
├── src/
│   ├── calculator.py          # Implementação do AgeotypeCalculator e PhenoAge
│   └── standardizer.py        # Módulo LabUnitStandardizer para conversão de unidades
├── data/                      # Scripts de extração e referência NHANES
├── notebooks/                 # Exploração de dados e validação estatística (Jupyter)
├── tests/                     # Testes unitários de conversão e cálculo
├── requirements.txt           # Dependências do projeto
└── README.md
