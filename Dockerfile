# 使用輕量版的 Python 映像檔
FROM python:3.12-slim

# 設定容器內的工作目錄
WORKDIR /app

# 避免 Python 產生 .pyc 檔案，並讓 log 即時輸出
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 先複製相依套件清單，利用 Docker 的 Layer Cache 機制加速後續建置
COPY requirements.txt .

# 安裝套件
RUN pip install --no-cache-dir -r requirements.txt

# 複製其餘的專案檔案
COPY . .

# 預設執行 Mapillary 下載，可在 docker run 時覆蓋 command
CMD ["python", "download_taiwan_mapillary.py", "--help"]