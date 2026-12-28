"""
Ponto de entrada – Simulador de Leitura de Subvocalização.

Inicializa todos os componentes, treina o classificador (ou carrega modelo
existente), executa a simulação em tempo real e exibe visualizações ao vivo.

Parâmetros configuráveis estão definidos abaixo (ou em config.py).
"""

# --------------------------------------------------------------------------- #
# CONFIGURAÇÕES (altere conforme necessário)
# --------------------------------------------------------------------------- #
MIC_SAMPLE_RATE = 16000       # Hz
MIC_BIT_DEPTH = 16            # bits
MIC_NOISE_FLOOR = -85         # dBFS

TABLE_LENGTH = 1.5            # m
TABLE_WIDTH = 0.8             # m
TABLE_THICKNESS = 0.02        # m (2 cm)
TABLE_YOUNG_MODULUS = 10e9    # Pa
TABLE_DENSITY = 700           # kg/m³

N_CLASSES = 4                 # 0=silêncio, 1=palavra, 2=ruído, 3=subvocal
EPOCHS = 20                   # treinamento inicial
BATCH_SIZE = 32

SIMULATION_DURATION = 30      # segundos
SHOW_VIBRATIONS = True        # plotar movimento da mesa

# --------------------------------------------------------------------------- #
# IMPORTS
# --------------------------------------------------------------------------- #
import os
import sys
import time
import numpy as np

# Add project root to sys.path so sub‑packages are importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hardware.microphone import MEMSMicrophone
from hardware.accelerometer import TableAccelerometer
from hardware.signal_generator import subvocal_burst, ambient_noise
from physics.table_vibration import TableVibration
from physics.air_propagation import propagate_signal
from signal_processing.filters import apply_filter, notch_filter
from signal_processing.features import extract_mfcc, extract_temporal_features
from neural_network.model import SubvocalClassifier
from neural_network.trainer import train_model
from neural_network.data_generator import generate_synthetic_dataset
from visualization.live_plot import LivePlot
from visualization.results_plot import plot_accuracy, plot_confusion_matrix

# --------------------------------------------------------------------------- #
# MAIN
# --------------------------------------------------------------------------- #
def main():
    print("=== Simulador de Leitura de Subvocalização ===\n")

    # ---- 1. Hardware / Physics components ----
    print("[STATUS] Iniciando componentes de hardware...")
    mic = MEMSMicrophone(
        sample_rate=MIC_SAMPLE_RATE,
        bit_depth=MIC_BIT_DEPTH,
        noise_floor_dbfs=MIC_NOISE_FLOOR,
        background_noise="white",
    )
    accel = TableAccelerometer(sample_rate=MIC_SAMPLE_RATE)
    table = TableVibration(
        length=TABLE_LENGTH,
        width=TABLE_WIDTH,
        thickness=TABLE_THICKNESS,
        young_modulus=TABLE_YOUNG_MODULUS,
        density=TABLE_DENSITY,
    )

    # ---- 2. Neural network ----
    print("[STATUS] Carregando modelo treinado ou treinando do zero...")
    model_path = "subvocal_best.h5"
    classifier = SubvocalClassifier(
        n_classes=N_CLASSES,
        input_type="spectrogram",
        conv_filters=32,
        lstm_units=64,
        dropout=0.3,
    )

    # Check if a saved model exists
    if os.path.exists(model_path):
        try:
            classifier.model.load_weights(model_path)
            print(f"[OK] Modelo carregado de {model_path}")
        except Exception as e:
            print(f"[WARN] Falha ao carregar modelo: {e}. Treinando do zero.")
            _train_new_model(classifier)
    else:
        _train_new_model(classifier)

    # ---- 3. Live visualisation ----
    live_plot = LivePlot()

    # ---- 4. Simulation loop ----
    print("\n[LIVE SIMULATION] Pressione Ctrl+C para parar...\n")
    simulation_paused = False
    history_classifications = []
    start_time = time.time()

    try:
        while time.time() - start_time < SIMULATION_DURATION:
            if simulation_paused:
                time.sleep(0.1)
                continue

            # a. Generate burst + ambient noise
            # Randomly choose scenario
            scenario = np.random.choice(["silence", "word", "noise", "subvocal"])
            if scenario == "silence":
                sig = ambient_noise(1.0, MIC_SAMPLE_RATE, noise_type="white") * 0.0316
                label_true = 0
            elif scenario == "word":
                sig = subvocal_burst(n_phonemes=3, sample_rate=MIC_SAMPLE_RATE, duration_per=0.25)
                if np.max(np.abs(sig)) > 0:
                    sig = sig / np.max(np.abs(sig)) * 0.8
                label_true = 1
            elif scenario == "noise":
                sig = ambient_noise(1.0, MIC_SAMPLE_RATE, noise_type="pink", n_talkers=2)
                if np.max(np.abs(sig)) > 0:
                    sig = sig / np.max(np.abs(sig))
                label_true = 2
            else:  # subvocal
                sig_clean = subvocal_burst(n_phonemes=3, sample_rate=MIC_SAMPLE_RATE, duration_per=0.25)
                if np.max(np.abs(sig_clean)) > 0:
                    sig_clean = sig_clean / np.max(np.abs(sig_clean)) * 0.8
                bg = ambient_noise(1.0, MIC_SAMPLE_RATE, noise_type="pink", n_talkers=1)
                rms_clean = np.sqrt(np.mean(sig_clean ** 2))
                rms_bg = np.sqrt(np.mean(bg ** 2))
                mix = rms_clean / (3.16 * rms_bg) if rms_bg > 0 else 1.0
                sig = sig_clean + bg * mix
                sig = np.clip(sig, -1, 1)
                label_true = 3

            # b. Microphone capture (noise + quantisation)
            recorded = mic.read(sig)

            # c. Table vibration (optional)
            if SHOW_VIBRATIONS:
                disp = table.compute_displacement(
                    force_location=(TABLE_LENGTH / 2, TABLE_WIDTH / 2),
                    force_magnitude=0.5,
                    time=0.01,
                )
                print(f"Vibração mesa: {disp[0]:.3f} mm")

            # d. Extract features
            # Convert int16 to float for processing
            float_sig = recorded.astype(np.float32) / 32768.0

            # Notch filter to remove 60 Hz hum
            float_sig = notch_filter(float_sig, MIC_SAMPLE_RATE, freq_hz=60.0, q=30.0)
            # Low-pass 4 kHz
            float_sig = apply_filter(float_sig, order=4, cutoff_freq=4000, fs=MIC_SAMPLE_RATE, btype="lowpass")

            # e. Extract spectrogram (128×128) for classification
            from signal_processing.features import compute_spectrogram
            S, _ = compute_spectrogram(float_sig, MIC_SAMPLE_RATE, nperseg=256)
            # Normalise and resize to 128×128 (same as data generator)
            S_norm = (S - S.min()) / (S.max() - S.min() + 1e-9)
            # Pad/crop to 128x128 using simple method
            if S_norm.shape[0] != 128:
                if S_norm.shape[0] > 128:
                    S_norm = S_norm[:128, :]
                else:
                    pad = 128 - S_norm.shape[0]
                    S_norm = np.pad(S_norm, ((0, pad), (0, 0)), mode="constant")
            if S_norm.shape[1] != 128:
                if S_norm.shape[1] > 128:
                    S_norm = S_norm[:, :128]
                else:
                    pad = 128 - S_norm.shape[1]
                    S_norm = np.pad(S_norm, ((0, 0), (0, pad)), mode="constant")

            # Add channel dimension (batch, 128, 128, 1)
            X = S_norm[np.newaxis, ..., np.newaxis]

            # f. Classify
            probs = classifier.model.predict(X, verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            class_names = ["Silêncio", "Palavra", "Ruído", "Subvocalização"]
            pred_name = class_names[pred_idx]
            confidence = float(probs[pred_idx]) * 100

            # g. Update visualisation
            live_plot.update(float_sig, probs)

            # h. Print classification
            energy = float(np.sqrt(np.mean(float_sig ** 2)))
            noise_floor = -62  # dummy
            print(f"Sinal captado: energia {energy:.2f}, ruído fundo: {noise_floor}dBFS")
            print(f"Classificação: {pred_name} ({confidence:.1f}%)  [{_bar(confidence)}]  "
                  f"{probs[1]*100:.1f}% palavra, {probs[2]*100:.1f}% ruído")
            print("-" * 60)

            history_classifications.append((pred_idx, probs))
            time.sleep(0.5)  # slow down for demo

    except KeyboardInterrupt:
        print("\n[INFO] Simulação interrompida pelo usuário.")
    finally:
        print("[INFO] Encerrando simulação.")
        # Show final results (accuracy placeholder)
        # Since we don't have test labels in this demo, just exit.
        live_plot.show()


def _train_new_model(classifier: SubvocalClassifier):
    """Helper to generate dataset and train the model."""
    print("[SIMULATION] Gerando dataset sintético...")
    (x_train, y_train), (x_valid, y_valid), (x_test, y_test) = generate_synthetic_dataset(
        n_samples=5000, val_split=0.1, test_split=0.1, random_seed=42
    )

    # Reshape for spectrogram input: (N, 128, 128) -> (N, 128, 128, 1)
    x_train = x_train[..., np.newaxis]
    x_valid = x_valid[..., np.newaxis]
    x_test = x_test[..., np.newaxis]

    print("[TRAINING] Iniciando treinamento...")
    history = train_model(
        classifier,
        (x_train, y_train),
        (x_valid, y_valid),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
    )

    # Evaluate
    test_loss, test_acc = classifier.model.evaluate(x_test, y_test, verbose=0)
    print(f"[OK] Melhor acurácia válida: {max(history.history.get('val_accuracy', [0]))*100:.2f}%")
    print(f"[OK] Acurácia de teste: {test_acc*100:.2f}%")

    # Plot results
    try:
        plot_accuracy(history)
        # Confusion matrix
        y_pred = np.argmax(classifier.model.predict(x_test, verbose=0), axis=1)
        plot_confusion_matrix(y_test, y_pred, labels=["Silêncio", "Palavra", "Ruído", "Subvocalização"])
    except Exception as e:
        print(f"[WARN] Falha ao plotar resultados: {e}")


def _bar(confidence: float, width: int = 12) -> str:
    """Return a simple ASCII progress bar for a percentage."""
    filled = int(confidence / 100 * width)
    return "█" * filled + "░" * (width - filled)


if __name__ == "__main__":
    main()