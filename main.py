#codigo da dedequisão
import cv2
import cvlib as cv
from cvlib.object_detection import draw_bbox
import requests
import time
import os

# ——— CONFIGURAÇÃO ———
# Limiar de confiança mínimo para considerar a detecção
CONF_THRESHOLD = 0.5

# Telegram bot
TELEGRAM_TOKEN = 'SEU_TOKEN_AQUI'
TELEGRAM_CHAT_ID = 'CHAT_ID_DO_PROFESSOR'
TELEGRAM_URL = f'https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage'

# intervalo mínimo entre alertas (em segundos)
ALERT_COOLDOWN = 10

# caminho para arquivo de som (pode ser .wav ou .mp3)
BEEP_FILE = 'alerta.wav'

# ——— FUNÇÕES ———
def send_telegram_alert(text):
    data = {'chat_id': TELEGRAM_CHAT_ID, 'text': text}
    try:
        requests.post(TELEGRAM_URL, data=data, timeout=5)
    except Exception as e:
        print("Erro ao enviar Telegram:", e)

def play_beep():
    if os.name == 'nt':
        import winsound
        winsound.PlaySound(BEEP_FILE, winsound.SND_FILENAME)
    else:
        # no Linux/Mac use aplay ou mpg123
        os.system(f'aplay {BEEP_FILE} >/dev/null 2>&1')

# ——— LAÇO PRINCIPAL ———
def main():
    cap = cv2.VideoCapture(0)
    last_alert = 0

    if not cap.isOpened():
        print("Não foi possível acessar a webcam")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # detecta objetos
        bbox, labels, confidences = cv.detect_common_objects(
            frame, confidence=CONF_THRESHOLD, model='yolov3')

        # desenha retângulos
        out = draw_bbox(frame, bbox, labels, confidences)

        # verifica se 'cell phone' está entre os labels com confiança suficiente
        phones = [(l, c) for l, c in zip(labels, confidences)
                  if l == 'cell phone' and c >= CONF_THRESHOLD]

        now = time.time()
        if phones and now - last_alert > ALERT_COOLDOWN:
            last_alert = now
            msg = f"ATENÇÃO: celular detectado! Confiança: {phones[0][1]:.2f}"
            print(msg)
            play_beep()
            send_telegram_alert(msg)

        cv2.imshow('Deteccao de Celular', out)

        # tecla q para sair
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
