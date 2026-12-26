"""Usage: python predict.py input.csv [output.csv]
input.csv needs a column 'url' (phishing CNN) or 'events' (HDFS LSTM, e.g. "E5 E22 E11" or "[E5,E22,E11]").
Adds: score (0..1) and alert (0/1) using the validation threshold saved with the model."""
import sys, re
from pathlib import Path
import pandas as pd, torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
MODELS = Path(__file__).parent / "models"

class CharCNN(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size=5)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(128, 1)
    def forward(self, x):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2))).amax(dim=2)
        return self.out(self.drop(h)).squeeze(1)

class LogLSTM(nn.Module):
    def __init__(self, E):
        super().__init__()
        self.emb = nn.Embedding(E, 16, padding_idx=0)
        self.lstm = nn.LSTM(16, 64, batch_first=True)
        self.out = nn.Linear(64, 1)
    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.out(h[-1]).squeeze(1)

def main(inp, out):
    df = pd.read_csv(inp)
    if "url" in df.columns:
        ck = torch.load(MODELS / "cnn_url.pt"); model = CharCNN(len(ck["vocab"]) + 2)
        seqs = [list(str(u)) for u in df["url"]]
    elif "events" in df.columns:
        ck = torch.load(MODELS / "rnn_log.pt"); model = LogLSTM(len(ck["vocab"]) + 2)
        seqs = [re.findall(r"E\d+", str(s)) for s in df["events"]]
    else:
        sys.exit("input needs a column 'url' or 'events'")
    if any(len(s) == 0 for s in seqs):
        sys.exit("some rows are empty or contain no events")
    model.load_state_dict(ck["state"]); model.eval()
    L = ck["L"]
    X = torch.zeros(len(seqs), L, dtype=torch.long); n = torch.zeros(len(seqs), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids = [ck["vocab"].get(t, 1) for t in s[:L]]
        X[r, :len(ids)] = torch.tensor(ids); n[r] = len(ids)
    with torch.no_grad():
        logits = [model(X[i:i+512]) if "url" in df.columns else model(X[i:i+512], n[i:i+512])
                  for i in range(0, len(X), 512)]
    df["score"] = torch.sigmoid(torch.cat(logits)).numpy()
    df["alert"] = (df["score"] >= ck["threshold"]).astype(int)
    df.to_csv(out, index=False)
    print(f"{len(df)} rows, {int(df.alert.sum())} alerts -> {out}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else str(Path(sys.argv[1]).with_suffix("")) + "_scored.csv")
