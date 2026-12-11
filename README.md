# 專案目錄

- `SCCE-DMKD-main/`：原論文提供的程式碼
- `experiments/mnist/`：我們的實作內容

# 執行

切換到專案目錄：

```bash
cd experiments/mnist/
```

安裝相依套件：

```bash
pip install -r requirements.txt
```

執行實驗（`--beta` 為必填，須為一個正整數）：

```bash
python run_mnist.py --beta 20
```

若要同時輸出圖表，加上 `--plot`：

```bash
python run_mnist.py --beta 20 --plot
```