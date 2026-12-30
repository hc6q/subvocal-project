# Simulador de Leitura de Subvocalização

## Descrição
Projeto Python para simulação avançada de leitura de subvocalização via sensor não-contato na mesa. O sistema modelo todo o fluxo: captura de sinal físico, modelagem de componentes reais, física de vibrações/propagação de som e treinamento/classificação por rede neural — tudo implementado do zero sem usar libraries prontas de reconhecimento de fala.

## Estrutura do Projeto
```
subvocal_sim/
├── main.py                       # Ponto de entrada: simulação completa
├── requirements.txt              # Dependências pip
├── README.md                     # Manual de uso
│
├── hardware/                     # Modelagem de componentes de hardware
│   ├── __init__.py
│   ├── microphone.py             # MEMS microfone + ADC (ruído interno, quantização)
│   ├── accelerometer.py          # Acelerômetro mesa (vibrações estruturais)
│   └── signal_generator.py       # Gerador de sinais sintéticos
│
├── physics/                      # Modelos físicos de propagação
│   ├── __init__.py
│   ├── table_vibration.py        # Física vibração mesa (equação de onda 1D/2D, modos normais)
│   └── air_propagation.py        # Propagação som no ar (atenução, reflexos)
│
├── signal_processing/            # Processamento de sinal digital
│   ├── __init__.py
│   ├── filters.py                # Filtros passa-baixa/alta, notch, resampling
│   └── features.py               # Extração MFCC, espectrograma, features temporais
│
├── neural_network/               # Arquitetura e treinamento IA
│   ├── __init__.py
│   ├── model.py                  # CNN/LSTM para classificação (palavra/ruído/silêncio)
│   ├── trainer.py                # Loop de treinamento com dados sintéticos
│   └── data_generator.py         # Geração de dataset etiquetado sintético
│
└── visualization/                # Plots e UI em tempo real
    ├── __init__.py
    ├── live_plot.py              # Animação espectro/confiança
    └── results_plot.py           # Gráficos finais (acurácia, confusão)
```

## Requisitos
Ver o arquivo `requirements.txt`. As principais dependências são:
- `numpy`, `scipy`, `matplotlib`
- `tensorflow>=2.15.0` ou `pytorch>=2.1.0`
- `sounddevice`, `pandas`

## Execução

### 1. Instalação
```bash
cd subvocal_sim
python -m pip install -r requirements.txt
```

### 2. Execução inicial (treina do zero e inicia simulação)
```bash
python main.py
```

No primeiro execução:
- O modelo será treinado com 5000 amostras sintéticas
- Acurácia esperada: ~99%+ após convergência
- O modelo salvo em `subvocal_best.h5`

### 3. Parâmetros configuráveis
No início de `main.py` (ou `config.py`), o usuário pode alterar:

```python
# Parâmetros do sensor
MIC_SAMPLE_RATE = 16000       # Hz
MIC_BIT_DEPTH = 16            # bits
MIC_NOISE_FLOOR = -85         # dBFS

# Parâmetros da mesa
TABLE_LENGTH = 1.5            # m
TABLE_WIDTH = 0.8             # m
TABLE_THICKNESS = 0.02        # m (2cm)
TABLE_YOUNG_MODULUS = 10e9    # Pa
TABLE_DENSITY = 700           # kg/m³

# Parâmetros da rede neural
N_CLASSES = 4                 # 0=silêncio, 1=palavra, 2=ruído, 3=subvocal
EPOCHS = 20                   # treinamento inicial
BATCH_SIZE = 32

# Cenário de simulação
SIMULATION_DURATION = 30      # segundos
SHOW_VIBRATIONS = True        # plotar movimento da mesa
```

## Funcionamento
Ao executar, o simulador:
1. Inicializa todos os componentes (microfone, acelerômetro, tabela, classificador)
2. Carrega modelo treinado ou inicia treinamento do zero
3. Executa loop de simulação em tempo real que:
   - Gera bursts de subvocalização simulados + ruído de fundo
   - Passa pelo modelo do microfone (ruído interno + quantização)
   - Calcula vibração da mesa no ponto do sensor
   - Extrai features (MFCC + features espectrais)
   - Classifica com rede neural
   - Atualiza visualização ao vivo
4. Mostra classificação + confiança por segundo

## Classes de classificação
- `0`: Silêncio (ruído apenas)
- `1`: Palavra (burst de subvocalização)
- `2`: Ruído (ambient noise - ventilador, tráfego, talkers)
- `3`: Subvocalização (sinal de subvocalização + ruído de fundo)

## Visualização
- `live_plot.py`: Duas subplots - espectrograma em tempo real + barra de classificação de probabilidades
- `results_plot.py`: Gráfico de acurácia ao longo das épocas e matriz de confusão

## Notas técnicas
- Todos os modelos físicos são simplificados mas corretos (equações de onda 1D para protótipo)
- Ruído interno do modelo é ligeiramente maior que ruído de quantização para ser realista
- Dataset de treinamento tem proporção balanceada entre as 4 classes
- Features MFCC são extraídas de segments 0.5s com sobreposição 50%
- Rede neural pequena (máx. 2M parâmetros) para rodar em tempo real em CPU comum
- Código modular - cada módulo importável separadamente para testes unitários