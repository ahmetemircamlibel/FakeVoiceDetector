import sys
import os
import time
import torch
import torchaudio.transforms as T
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QPushButton, QLabel, QFileDialog, QProgressBar, 
                             QFrame, QHBoxLayout, QMessageBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QIcon, QColor

from preprocess import AudioPreprocessor
from model import ResNet18FakeVoiceDetector

# --- Configuration ---
MODEL_PATH = "checkpoints/best_model.pth"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class PredictionThread(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, audio_path, model, preprocessor, mel_transform, amplitude_to_db):
        super().__init__()
        self.audio_path = audio_path
        self.model = model
        self.preprocessor = preprocessor
        self.mel_transform = mel_transform
        self.amplitude_to_db = amplitude_to_db

    def run(self):
        try:
            # Fake processing time for UI animation
            time.sleep(1.0)
            
            waveform = self.preprocessor.process(self.audio_path)
            features = self.mel_transform(waveform)
            features = self.amplitude_to_db(features)
            
            features = features.unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                outputs = self.model(features)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                prob_real = probabilities[0][0].item() * 100
                prob_fake = probabilities[0][1].item() * 100
                
                predicted_class = torch.argmax(outputs, 1).item()
                
                self.finished.emit({
                    'class': predicted_class,
                    'prob_real': prob_real,
                    'prob_fake': prob_fake
                })
        except Exception as e:
            self.error.emit(str(e))


class DeepfakeDetectorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.audio_path = None
        self.initUI()
        self.initAI()

    def initAI(self):
        self.model = ResNet18FakeVoiceDetector(num_classes=2, pretrained=False)
        if os.path.exists(MODEL_PATH):
            self.model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        else:
            QMessageBox.warning(self, "Uyarı", "Eğitilmiş model bulunamadı! Program şu an rastgele değerler üretecektir. Lütfen train.py'nin bitmesini bekleyin.")
        
        self.model.to(DEVICE)
        self.model.eval()
        
        self.preprocessor = AudioPreprocessor(target_sample_rate=16000, target_duration=4.0)
        self.mel_transform = T.MelSpectrogram(
            sample_rate=16000,
            n_mels=64,
            n_fft=1024,
            hop_length=512
        )
        self.amplitude_to_db = T.AmplitudeToDB()

    def initUI(self):
        self.setWindowTitle("AI Voice Detection System")
        self.setFixedSize(600, 450)
        
        # Dark Theme Style
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e2e;
            }
            QLabel {
                color: #cdd6f4;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QPushButton {
                background-color: #89b4fa;
                color: #1e1e2e;
                border-radius: 8px;
                padding: 10px;
                font-weight: bold;
                font-size: 14px;
                border: none;
            }
            QPushButton:hover {
                background-color: #b4befe;
            }
            QPushButton:disabled {
                background-color: #585b70;
                color: #a6adc8;
            }
            QProgressBar {
                border: 2px solid #313244;
                border-radius: 5px;
                text-align: center;
                color: white;
                font-weight: bold;
                background-color: #181825;
            }
            QProgressBar::chunk {
                background-color: #a6e3a1;
                border-radius: 3px;
            }
            QFrame#DropFrame {
                border: 2px dashed #6c7086;
                border-radius: 15px;
                background-color: #181825;
            }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(30, 30, 30, 30)
        main_layout.setSpacing(20)

        # Title
        title_label = QLabel("🎙️ AI Voice Detection")
        title_label.setFont(QFont("Segoe UI", 24, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        subtitle = QLabel("Ses dosyasının yapay zeka olup olmadığını test edin")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #a6adc8; font-size: 12px;")
        main_layout.addWidget(subtitle)

        # Drop Zone (Frame)
        self.drop_frame = QFrame()
        self.drop_frame.setObjectName("DropFrame")
        self.drop_frame.setMinimumHeight(150)
        drop_layout = QVBoxLayout()
        
        self.file_label = QLabel("Dosya Seçmek İçin Tıklayın\n(.wav, .mp3, .flac)")
        self.file_label.setAlignment(Qt.AlignCenter)
        self.file_label.setFont(QFont("Segoe UI", 12))
        self.file_label.setStyleSheet("color: #bac2de;")
        drop_layout.addWidget(self.file_label)
        
        self.drop_frame.setLayout(drop_layout)
        self.drop_frame.mousePressEvent = self.openFileNameDialog
        main_layout.addWidget(self.drop_frame)

        # Buttons
        self.analyze_btn = QPushButton("🚀 Sesi Analiz Et")
        self.analyze_btn.setMinimumHeight(45)
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.clicked.connect(self.startAnalysis)
        main_layout.addWidget(self.analyze_btn)

        # Results area
        self.result_label = QLabel("")
        self.result_label.setFont(QFont("Segoe UI", 16, QFont.Bold))
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.hide()
        main_layout.addWidget(self.result_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.hide()
        main_layout.addWidget(self.progress_bar)

        central_widget.setLayout(main_layout)

    def openFileNameDialog(self, event):
        options = QFileDialog.Options()
        fileName, _ = QFileDialog.getOpenFileName(self, "Ses Dosyası Seç", "", "Audio Files (*.wav *.mp3 *.flac *.ogg *.m4a)", options=options)
        if fileName:
            self.audio_path = fileName
            filename_only = os.path.basename(fileName)
            self.file_label.setText(f"📁 Seçilen Dosya:\n{filename_only}")
            self.file_label.setStyleSheet("color: #a6e3a1; font-weight: bold;")
            self.analyze_btn.setEnabled(True)
            self.result_label.hide()
            self.progress_bar.hide()

    def startAnalysis(self):
        if not self.audio_path:
            return
            
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.setText("⏳ Analiz Ediliyor...")
        self.result_label.hide()
        self.progress_bar.hide()
        
        # Start background thread
        self.thread = PredictionThread(self.audio_path, self.model, self.preprocessor, self.mel_transform, self.amplitude_to_db)
        self.thread.finished.connect(self.onAnalysisFinished)
        self.thread.error.connect(self.onAnalysisError)
        self.thread.start()

    def onAnalysisFinished(self, result):
        self.analyze_btn.setEnabled(True)
        self.analyze_btn.setText("🚀 Sesi Analiz Et")
        
        self.result_label.show()
        self.progress_bar.show()
        
        if result['class'] == 1:
            self.result_label.setText("⚠️ SAHTE SES TESPİT EDİLDİ (DEEPFAKE)")
            self.result_label.setStyleSheet("color: #f38ba8;")
            self.progress_bar.setStyleSheet("QProgressBar::chunk { background-color: #f38ba8; }")
            self.progress_bar.setValue(int(result['prob_fake']))
            self.progress_bar.setFormat(f"Sahte Olma Olasılığı: %p%")
        else:
            self.result_label.setText("✅ GERÇEK İNSAN SESİ TESPİT EDİLDİ")
            self.result_label.setStyleSheet("color: #a6e3a1;")
            self.progress_bar.setStyleSheet("QProgressBar::chunk { background-color: #a6e3a1; }")
            self.progress_bar.setValue(int(result['prob_real']))
            self.progress_bar.setFormat(f"Gerçek Olma Olasılığı: %p%")

    def onAnalysisError(self, error_msg):
        self.analyze_btn.setEnabled(True)
        self.analyze_btn.setText("🚀 Sesi Analiz Et")
        QMessageBox.critical(self, "Hata", f"Analiz sırasında bir hata oluştu:\n{error_msg}")


if __name__ == '__main__':
    app = QApplication(sys.argv)
    
    # Optional: Set global font
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    
    ex = DeepfakeDetectorApp()
    ex.show()
    sys.exit(app.exec_())
