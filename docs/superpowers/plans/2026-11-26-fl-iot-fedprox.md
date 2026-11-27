# FL-IoT: FedAvg vs FedProx + ONNX Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** CICIoT2023 üzerinde, Non-IID istemcilerle MLP ve GRU için FedAvg ile FedProx'u karşılaştırmak; modelleri ONNX ile laptop CPU'da ölçmek; aynı FL kodunu 3 zonlu, TLS'li bir Docker kurulumunda kanıtlarıyla göstermek.

**Architecture:**
- Tek Python paketi `fliot`: veri hazırlama, bölme, modeller, eğitim çekirdeği, Flower `ClientApp`/`ServerApp`, ONNX ölçümü ve rapor tabloları.
- Taramalar Flower simulation ile koşar.
- Aynı uygulama `deploy/` altındaki Docker Compose ile superlink/supernode olarak dağıtık çalışır. Bu kurulumda iptables firewall konteyneri, TLS ve node kimlik doğrulaması vardır.
- Demo script'i kanıtları `evidence/*.json` olarak yazar. `report_tables.py` beklenen/gerçekleşen tablosunu bu dosyalardan ve `results/` klasöründen üretir.

**Tech Stack:** Python 3.11, PyTorch (CPU), flwr[simulation], onnx, onnxruntime, scikit-learn, pandas, pyarrow, matplotlib, pytest, Docker Compose, iptables, openssl, tcpdump.

**Spec:** `docs/superpowers/specs/2026-11-26-fl-iot-fedprox-design.md`

## Ön koşullar (kullanıcı yapar, ajan yapamaz)

1. Yönetici PowerShell'de `wsl --install -d Ubuntu` komutunu çalıştır, sonra yeniden başlat.
2. Docker Desktop'ı kur. Lisans koşullarını onayla. Ayarlar > Resources > WSL integration altında Ubuntu'yu aç.
3. CICIoT2023 CSV dosyalarını UNB/CIC sitesinden indir. Dosyaları `data/raw/` altına koy (`*.csv`, ~169 dosya).
4. Git Bash ile `cd fl-iot`. Aşağıdaki tüm komutlar bu kabuktan çalışır.

## Global Constraints

- Tüm komutlar Windows'ta Git Bash ile, repo kökünden çalışır. Script'ler `.sh` uzantılıdır. Python, `.venv/Scripts/python` (Windows Python 3.12 venv) ile çağrılır; Docker, Windows `docker` CLI ile (Docker Desktop, WSL2 backend).
- Python 3.12. Sürümler `requirements.txt` içinde `==` ile sabitlenir. flwr için en son kararlı 1.x sürümü seçilir ve sürüm README'ye yazılır.
- Etiket 8 sınıftır. Sıra sabittir: `["Benign","DDoS","DoS","Recon","Web","BruteForce","Spoofing","Mirai"]`. İndeksler bu sıraya göre 0–7.
- Öznitelik sayısı F=39, pencere uzunluğu T=10, stride=10 (örtüşmesiz).
- Ham veri düzeni: `data/raw/CSV/<SaldırıKlasörü>/*.pcap.csv` (CICIoT2023 `CSV.zip`, 34 klasör, 309 dosya). CSV'lerde etiket sütunu yok; etiket dosyanın üst klasör adından `map_label` ile türetilir. `MERGED_CSV` kullanılmaz (karıştırılmış, pcap sırası yok).
- Bölme oranları 0.7 / 0.1 / 0.2 (train/val/test), pencere düzeyinde ve tabakalı. Scaler yalnız train satırlarıyla fit edilir.
- Simülasyonda N=10 istemci, dağıtık demoda 5 supernode. α ∈ {0.1, 0.5, 1.0} ve `iid`.
- FL: R=30, E=2, batch 256, SGD lr=0.05, momentum=0.9, tüm istemciler her turda katılır.
- μ adayları {0.001, 0.01, 0.1}. μ seçimi validation macro-F1 ile yapılır, asla test ile yapılmaz.
- Seed'ler {0, 1, 2}. Her rastgelelik kaynağı `seed` parametresinden türetilir.
- ONNX parity: max |Δlogit| < 1e-4 ve argmax %100 eşleşmeli. Benchmark: 50 ısınma ve 1000 ölçüm iterasyonu; batch {1, 32, 256}; thread {1, os.cpu_count()}.
- IP planı:
  - edge 10.10.0.0/24, agg 10.20.0.0/24, infer 10.30.0.0/24.
  - superlink 10.20.0.10, serverapp 10.20.0.11, supernode-i 10.10.0.(10+i), inference 10.30.0.10.
  - fw her zonda `.254` adresini alır. Spec'te `.1` yazıyordu; `.1` Docker'ın bridge gateway'i olarak ayrılmış (builder kararı).
- README, rapor iskeleti ve kanıt açıklamaları Türkçe. Kod tanımlayıcıları İngilizce.
- Çıktı yolları:
  - `results/<run_id>/{metrics.csv,config.json,model.pt}`
  - `results/onnx/{benchmark.csv,parity.json}`
  - `evidence/sN.json`
  - `report/figures/*.png`, `report/tables/*.md`

## Review Focus

1. **Ham CSV'de NaN/±inf.** CICIoT2023'te bazı oran sütunlarında inf görülür. Bu satırlar scaler'a girmeden düşürülmeli. Pencere sürekliliği için, inf içeren satır o pencereyi geçersiz kılar. (Task 1'de test)
2. **α=0.1'de boş veya çok küçük istemci.** Dirichlet bölme her istemciye en az `min_size` pencere vermeli. 1 sınıflı bir istemci eğitimi çökertmemeli. (Task 2 ve Task 5'te test)
3. **GRU'nun INT8'e çevrilememesi.** `quantize_dynamic` GRU op'unu dönüştürmeyebilir. Benchmark çökmemeli. `int8_quantized_ops` sütunu kaç op'un çevrildiğini, gerekirse 0'ı, yazmalı. (Task 7'de test)
4. **Çıkarım API'sine bozuk girdi.** Geçersiz JSON, 39 olmayan uzunluk, NaN, 1024'ten büyük batch ve string değerler HTTP 400 dönmeli, süreç ayakta kalmalı. (Task 9'da test)
5. **Eğitim ortasında supernode kaybı.** Strateji `accept_failures=True` olmalı. Dağıtıkta `min_fit_clients=3`, `min_available_clients=3`. Tur, kalan istemcilerle tamamlanmalı. (Task 5'te simülasyonda başarısız istemci testi, Task 10'da S4)

---

### Task 1: İskelet + veri hattı

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `.gitignore` (`data/`, `results/`, `evidence/*.pcap`, `deploy/certs/out/`, `.venv/`)
- Create: `src/fliot/__init__.py`, `src/fliot/data.py`
- Test: `tests/test_data.py`, `tests/conftest.py` (sentetik fixture: `raw/CSV/Benign_Final/a.pcap.csv` ve `raw/CSV/DDoS-ICMP_Flood/b.pcap.csv`, her biri 200 satır × 39 öznitelik, etiket sütunu yok)

**Interfaces:**
- Produces:
  - `CLASSES: list[str]` (Global Constraints'teki sıra), `F=39`, `T=10`
  - `map_label(raw: str) -> int`
  - `FEATURES: list[str]`: CICIoT2023 `CSV.zip` başlığındaki 39 sütun, başlıktaki sırayla sabit liste (`Header_Length` … `Variance`).
  - `read_csv_clean(path: Path) -> pd.DataFrame`: `FEATURES` sütunları (float) + `label:int` = `map_label(path.parent.name)`. Başlık `FEATURES` ile uyuşmazsa `ValueError`.
  - `make_windows(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]`: `X: (n,T,F) float32` ve `y_rows: (n,T) int64`. Pencereler dosya içi ardışık satırlardan kurulur, stride=T. NaN veya inf içeren pencere atılır.
  - `label_run_length(labels: np.ndarray) -> float`: ardışık aynı etiket serilerinin ortalama uzunluğu.
  - `prepare(raw_dir: Path, out_dir: Path, cap_per_class: int = 15000, seed: int = 0) -> dict`: `raw_dir.rglob("*.csv")` ile dosyaları bulur. Yazdığı dosyalar:
    - `out_dir/{train,val,test}.npz`: anahtarlar `X`, `y_rows`. Train satırlarıyla fit edilen scaler, üç kümenin hepsine uygulanmış olur.
    - `out_dir/scaler.json`: `mean`, `scale`.
    - `out_dir/meta.json`: sınıf sayımları, `mean_label_run_length`, `n_files`.
  - `load_split(split: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray]`
  - `window_labels(y_rows) -> np.ndarray`: `y_rows[:, -1]`
  - CLI: `python -m fliot.data --raw data/raw --out data/processed`

- [ ] **Step 1: Testleri yaz** (`tests/test_data.py`)

```python
@pytest.mark.parametrize("raw,cls", [
    ("BenignTraffic","Benign"), ("Benign_Final","Benign"), ("DDoS-PSHACK_FLOOD","DDoS"), ("DDoS-ICMP_Flood","DDoS"), ("DoS-UDP_Flood","DoS"),
    ("Recon-PortScan","Recon"), ("VulnerabilityScan","Recon"), ("SqlInjection","Web"),
    ("XSS","Web"), ("CommandInjection","Web"), ("Backdoor_Malware","Web"),
    ("Uploading_Attack","Web"), ("BrowserHijacking","Web"),
    ("DictionaryBruteForce","BruteForce"), ("MITM-ArpSpoofing","Spoofing"),
    ("DNS_Spoofing","Spoofing"), ("Mirai-greeth_flood","Mirai")])
def test_map_label(raw, cls): assert CLASSES[map_label(raw)] == cls

def test_map_label_unknown_raises():
    with pytest.raises(ValueError): map_label("Foo")

def test_windows_shape_and_no_cross_file(raw_dir):  # 2 dosya × 200 satır
    df = read_csv_clean(next(raw_dir.glob("*.csv")))
    X, y = make_windows(df)
    assert X.shape == (20, 10, 39) and y.shape == (20, 10) and X.dtype == np.float32

def test_inf_row_drops_only_its_window(raw_dir_with_inf):  # satır 15'te inf
    X, _ = make_windows(read_csv_clean(next(raw_dir_with_inf.glob("*.csv"))))
    assert X.shape[0] == 19 and np.isfinite(X).all()

def test_prepare_splits_disjoint_and_scaled(raw_dir, tmp_path):
    meta = prepare(raw_dir, tmp_path, cap_per_class=100, seed=0)
    n = {s: load_split(s, tmp_path)[0].shape[0] for s in ("train","val","test")}
    assert sum(n.values()) == 40 and n["test"] == 8
    Xtr, _ = load_split("train", tmp_path)
    assert abs(Xtr.reshape(-1, 39).mean()) < 0.1
    assert "mean_label_run_length" in meta

def test_prepare_deterministic(raw_dir, tmp_path):
    a = prepare(raw_dir, tmp_path/"a", seed=0); b = prepare(raw_dir, tmp_path/"b", seed=0)
    assert np.array_equal(load_split("test", tmp_path/"a")[0], load_split("test", tmp_path/"b")[0])
```

- [ ] **Step 2:** `pytest tests/test_data.py -v`. Beklenen: FAIL (`ImportError`).
- [ ] **Step 3: `data.py`'yi yaz.**
  - `map_label`: önek kuralları:
    - `Benign` → Benign
    - `DDoS` → DDoS
    - `DoS` → DoS
    - `Recon` veya `VulnerabilityScan` → Recon
    - `Mirai` → Mirai
    - `MITM` veya `DNS_Spoofing` → Spoofing
    - `DictionaryBruteForce` → BruteForce
    - `{SqlInjection, XSS, CommandInjection, Backdoor_Malware, Uploading_Attack, BrowserHijacking}` → Web
    - Diğer her şey `ValueError` verir.
  - **Önemli:** `DDoS` kontrolü `DoS`'tan önce yapılmalı.
  - `prepare`, bellek sınırlı çalışır: dosyaları tek tek okur. Her dosyadan, sınıf başına en fazla `ceil(cap_per_class / n_files) * 2` pencereyi rastgele tutar. Birleştirince sınıf başına `cap_per_class` pencereye kırpar. Ardından `sklearn.train_test_split` ile iki aşamalı tabakalı bölme yapar (0.2 test, sonra kalan içinden 0.125 val). `stratify` için `window_labels` kullanılır.
- [ ] **Step 4:** `pytest tests/test_data.py -v`. Beklenen: PASS.
- [ ] **Step 5: Gerçek veride çalıştır.** `python -m fliot.data --raw data/raw --out data/processed`.
  - Beklenen: `meta.json` dolar, her sınıfın sayısı > 0 olur.
  - `mean_label_run_length` değerini not et. Bu değer ≈1–2 ise satırlar karışık, yani zamansal sıra yok. Bu bulgu rapordaki sınırlılık maddesine girer.
- [ ] **Step 6: Commit.** `git add -A && git commit -m "feat(data): CICIoT2023 pencere hattı ve 8 sınıf eşleme"`

### Task 2: Non-IID bölme

**Files:** Create `src/fliot/partition.py`. Test `tests/test_partition.py`.

**Interfaces:**
- Consumes: `load_split`, `window_labels` (Task 1).
- Produces:
  - `dirichlet_partition(y: np.ndarray, n_clients: int, alpha: float, seed: int, min_size: int = 10) -> list[np.ndarray]`
  - `iid_partition(y, n_clients, seed) -> list[np.ndarray]`
  - `partition_path(data_dir: Path, scheme: str, seed: int, n_clients: int) -> Path`: `data_dir/partitions/{scheme}_n{n}_s{seed}.npz`. `scheme` ∈ `{"iid","a0.1","a0.5","a1.0"}`. Anahtarlar `c0..c{n-1}`.
  - CLI: `python -m fliot.partition --data data/processed --clients 10 --seeds 0 1 2`. Tüm şemaları yazar, ayrıca `--clients 5` (dağıtık demo için) çağrılır.

- [ ] **Step 1: Testleri yaz**

```python
def test_dirichlet_covers_all_once():
    y = np.repeat(np.arange(8), 500)
    parts = dirichlet_partition(y, 10, 0.1, seed=0)
    allidx = np.concatenate(parts)
    assert len(allidx) == len(y) and len(np.unique(allidx)) == len(y)

def test_dirichlet_min_size_and_deterministic():
    y = np.repeat(np.arange(8), 500)
    a = dirichlet_partition(y, 10, 0.1, seed=0); b = dirichlet_partition(y, 10, 0.1, seed=0)
    assert all(len(p) >= 10 for p in a) and all(np.array_equal(p, q) for p, q in zip(a, b))

def test_small_alpha_is_skewed_large_alpha_is_not():
    y = np.repeat(np.arange(8), 500)
    share = lambda ps: np.mean([np.bincount(y[p], minlength=8).max() / len(p) for p in ps])
    assert share(dirichlet_partition(y, 10, 0.1, 0)) > 0.6
    assert share(dirichlet_partition(y, 10, 100.0, 0)) < 0.3

def test_iid_balanced():
    y = np.repeat(np.arange(8), 500); parts = iid_partition(y, 10, 0)
    assert max(map(len, parts)) - min(map(len, parts)) <= 1
```

- [ ] **Step 2:** `pytest tests/test_partition.py -v`. Beklenen: FAIL.
- [ ] **Step 3: `partition.py`'yi yaz.**
  - Klasik sınıf başına Dirichlet: her sınıf için `rng.dirichlet([alpha]*n)` oranlarıyla indeksler bölünür.
  - En küçük parça `min_size` altında kalırsa aynı `rng` ile yeniden örneklenir. En fazla 100 deneme yapılır, aşılırsa `RuntimeError` verilir.
- [ ] **Step 4:** Testler PASS. Ardından gerçek veriyle CLI'yi `--clients 10` ve `--clients 5` için çalıştır.
- [ ] **Step 5: Commit.** `feat(partition): Dirichlet ve IID istemci bölmesi`

### Task 3: Modeller

**Files:** Create `src/fliot/models.py`. Test `tests/test_models.py`.

**Interfaces:**
- Produces:
  - `MLP(nn.Module)`: 39→128→64→8, ReLU, Dropout(0.2). Girdi `(B,39)`.
  - `GRUNet(nn.Module)`: `nn.GRU(39, 64, batch_first=True)`, son gizli durum → `Linear(64,8)`. Girdi `(B,10,39)`.
  - `build_model(name: str) -> nn.Module`: `name ∈ {"mlp","gru"}`.
  - `as_model_input(X: np.ndarray, y_rows: np.ndarray, name: str) -> tuple[torch.Tensor, torch.Tensor]`:
    - mlp: `(X.reshape(-1,39), y_rows.reshape(-1))`
    - gru: `(X, y_rows[:,-1])`
  - `get_weights(model) -> list[np.ndarray]`, `set_weights(model, weights) -> None`. `state_dict` sırası kullanılır.

- [ ] **Step 1: Testleri yaz:** `test_mlp_output_shape` `(32,8)` dönmeli. `test_gru_output_shape` `(32,8)` dönmeli. `test_as_model_input_mlp_flattens`: 4 pencerede 40 satır ve 40 etiket. `test_weights_roundtrip`: `set_weights(get_weights(m))` sonrası çıktı aynı. `test_unknown_model_raises`.
- [ ] **Step 2:** FAIL. **Step 3:** Yaz. **Step 4:** PASS.
- [ ] **Step 5: Commit.** `feat(models): MLP ve GRU`

### Task 4: Eğitim çekirdeği (FedProx proximal terimi dahil) + merkezi baz çizgi

**Files:** Create `src/fliot/train.py`, `src/fliot/centralized.py`. Test `tests/test_train.py`.

**Interfaces:**
- Consumes: Task 1 ve Task 3.
- Produces:
  - `set_seed(seed: int) -> None`: torch, numpy ve random için.
  - `train_local(model, X: torch.Tensor, y: torch.Tensor, epochs: int, lr: float = 0.05, momentum: float = 0.9, batch_size: int = 256, mu: float = 0.0, seed: int = 0) -> float`: ortalama kaybı döner.
    - `mu > 0` ise kayba `mu/2 * Σ‖w − w0‖²` eklenir. `w0`, fonksiyon girişinde parametrelerin `detach().clone()` kopyasıdır.
  - `evaluate(model, X, y, batch_size: int = 4096) -> dict`: `{"loss","accuracy","macro_f1"}`. `macro_f1` için `sklearn.f1_score(average="macro", labels=range(8), zero_division=0)` kullanılır.
  - CLI: `python -m fliot.centralized --model mlp|gru --seed S --epochs 20 --data data/processed --out results`.
    - Çıktı: `results/central_{model}_s{seed}/metrics.csv`. Sütunlar: `round,split,loss,accuracy,macro_f1`; round = epoch; split ∈ {val, test}.
    - Ayrıca `config.json` ve `model.pt` yazılır.

- [ ] **Step 1: Testleri yaz**

```python
def test_mu_zero_equals_plain_training():
    X, y = torch.randn(512, 39), torch.randint(0, 8, (512,))
    a, b = MLP(), MLP(); b.load_state_dict(a.state_dict())
    train_local(a, X, y, epochs=1, mu=0.0, seed=0)
    train_local(b, X, y, epochs=1, mu=0.0, seed=0)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))

def test_large_mu_keeps_weights_closer():
    X, y = torch.randn(512, 39), torch.randint(0, 8, (512,))
    base = MLP(); w0 = [p.detach().clone() for p in base.parameters()]
    dist = lambda m: sum(((p - q) ** 2).sum().item() for p, q in zip(m.parameters(), w0))
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    train_local(a, X, y, epochs=2, mu=0.0, seed=0); train_local(b, X, y, epochs=2, mu=10.0, seed=0)
    assert dist(b) < dist(a)

def test_single_class_client_trains():   # Review Focus 2
    X, y = torch.randn(64, 39), torch.zeros(64, dtype=torch.long)
    assert np.isfinite(train_local(MLP(), X, y, epochs=1))

def test_evaluate_keys_and_range():
    r = evaluate(MLP(), torch.randn(100, 39), torch.randint(0, 8, (100,)))
    assert set(r) == {"loss", "accuracy", "macro_f1"} and 0 <= r["macro_f1"] <= 1
```

- [ ] **Step 2:** FAIL. **Step 3:** Yaz. DataLoader shuffle, `torch.Generator().manual_seed(seed)` ile yapılır. **Step 4:** PASS.
- [ ] **Step 5: Duman testi.** `python -m fliot.centralized --model mlp --seed 0 --epochs 1` çalışmalı ve `metrics.csv` yazılmalı.
- [ ] **Step 6: Commit.** `feat(train): yerel eğitim, FedProx terimi, merkezi baz çizgi`

### Task 5: Flower ClientApp / ServerApp

**Files:**
- Create: `src/fliot/client_app.py`, `src/fliot/server_app.py`
- Modify: `pyproject.toml` (`[tool.flwr.app]` bloğu)
- Test: `tests/test_flower_sim.py`

**Interfaces:**
- Consumes: Task 2, Task 3, Task 4.
- Run config anahtarları (pyproject varsayılanları):

| Anahtar | Varsayılan |
|---|---|
| `num-server-rounds` | 30 |
| `local-epochs` | 2 |
| `model` | "mlp" |
| `strategy` | "fedavg" \| "fedprox" |
| `mu` | 0.0 |
| `scheme` | "a0.1" |
| `seed` | 0 |
| `num-clients` | 10 |
| `data-dir` | "data/processed" |
| `out-dir` | "results" |
| `min-clients` | 10 |
| `eval-split` | "val" \| "test" |

- İstemci kimliği `context.node_config["partition-id"]` değerinden okunur. Simülasyonda bunu Flower verir, dağıtıkta `--node-config "partition-id=i"` ile verilir. İstemci kendi `cN` indekslerini `partition_path(...)` dosyasından yükler.
- İstemci `fit`'te şunu çalıştırır: `train_local(..., mu=config.get("proximal_mu", 0.0))`. FedProx stratejisi bu değeri fit config'e kendisi koyar.
- Sunucu tarafında `evaluate_fn` her tur sonunda global modeli val **ve** test kümesinde değerlendirir. Satırları `results/{run_id}/metrics.csv` dosyasına ekler; sütunlar Task 4 ile aynı.
  - `run_id = f"{strategy}_{model}_{scheme}_mu{mu}_s{seed}"`
  - Son turda `model.pt` ve `config.json` yazılır.
- Strateji parametreleri: `fraction_fit=1.0`, `fraction_evaluate=0.0`, `min_fit_clients=min_available_clients=min-clients`, `accept_failures=True`.

- [ ] **Step 1: Testleri yaz.** Fixture olarak küçük `data_dir` kullanılır (Task 1 fixture'ından `prepare` ve Task 2 CLI ile 3 istemci).

```python
def test_sim_writes_metrics(tiny_data, tmp_path):
    run_sim(tiny_data, tmp_path, clients=3, rounds=2, strategy="fedprox", mu=0.01)
    m = pd.read_csv(next(tmp_path.glob("fedprox_*/metrics.csv")))
    assert set(m["round"]) >= {1, 2} and set(m["split"]) == {"val", "test"}

def test_sim_survives_failing_client(tiny_data, tmp_path, monkeypatch):  # Review Focus 5
    monkeypatch.setenv("FLIOT_FAIL_PARTITION", "2")   # bu istemci fit'te istisna fırlatır
    run_sim(tiny_data, tmp_path, clients=3, rounds=2, strategy="fedavg", min_clients=2)
    assert (next(tmp_path.glob("fedavg_*")) / "model.pt").exists()
```

  - `run_sim`, test içi yardımcıdır. `flwr.simulation.run_simulation` fonksiyonunu `backend_config={"client_resources":{"num_cpus":1}}` ile çağırır.
  - `FLIOT_FAIL_PARTITION` yalnız test kancasıdır. Kodda tek satırlık bir kontrol olarak kalır ve bir yorumla işaretlenir.
- [ ] **Step 2:** FAIL. **Step 3:** Yaz. **Step 4:** PASS.
- [ ] **Step 5: Duman testi.** `flwr run . --run-config "num-server-rounds=2 model='gru' strategy='fedprox' mu=0.01"`. Beklenen: `results/fedprox_gru_a0.1_mu0.01_s0/metrics.csv` 4 satır içerir.
- [ ] **Step 6: Commit.** `feat(fl): Flower ClientApp/ServerApp, FedAvg ve FedProx`

### Task 6: Tarama script'i

**Files:** Create `scripts/run_sweep.sh`, `src/fliot/select_mu.py`. Test `tests/test_select_mu.py`.

**Interfaces:**
- Produces:
  - `select_mu(results_dir: Path) -> float`: `fedprox_mlp_a0.1_mu*_s0` koşuları arasından **val** split'inde son turdaki macro-F1'i en yüksek olan μ değerini döner. Sonucu `results/mu_star.json` dosyasına yazar.
- `run_sweep.sh [--quick]` sırası:
  1. merkezi baz çizgi: 2 model × 3 seed
  2. μ taraması: MLP, a0.1, seed 0, μ ∈ {0.001, 0.01, 0.1}
  3. `select_mu`
  4. ana ızgara: 2 model × {fedavg, fedprox(μ*)} × {iid, a0.1, a0.5, a1.0} × 3 seed = 48 koşu
  - Zaten `model.pt` dosyası olan koşular atlanır, böylece script kaldığı yerden devam eder.
  - `--quick` modu: R=2, E=1, yalnız seed 0, yalnız mlp ve gru × a0.1. Hedef süre ≤ 10 dk.
  - Her koşunun süresi `results/timings.csv` dosyasına yazılır.

- [ ] **Step 1: Test yaz.** `test_select_mu_picks_val_not_test`: sahte üç koşu kurulur, birinde test macro-F1 en yüksek, başka birinde val en yüksek. Val'de en yüksek olanın μ'sü dönmeli.
- [ ] **Step 2:** FAIL. **Step 3:** Yaz. **Step 4:** PASS.
- [ ] **Step 5:** `bash scripts/run_sweep.sh --quick` çalıştır. Beklenen: hata yok, `mu_star.json` var, quick koşularının `metrics.csv` dosyaları var.
- [ ] **Step 6:** Tam taramayı arka planda başlat: `nohup bash scripts/run_sweep.sh > results/sweep.log 2>&1 &`. İlk 2 koşunun süresine bak. Toplam 8 saati aşacaksa R'yi 20'ye ya da `cap_per_class` değerini 10000'e düşür, gerekçesini `results/DEVIATIONS.md` dosyasına yaz.
- [ ] **Step 7: Commit.** `feat(sweep): tekrar başlatılabilir tarama ve val tabanlı μ seçimi`

### Task 7: ONNX export, parity, INT8, benchmark

**Files:** Create `src/fliot/onnx_bench.py`. Test `tests/test_onnx.py`.

**Interfaces:**
- Consumes: `build_model`, `as_model_input`, `load_split`; ayrıca `results/*/model.pt`.
- Produces:
  - `export_onnx(model, name: str, path: Path) -> Path`: opset 17, `dynamic_axes={"x":{0:"batch"},"logits":{0:"batch"}}`, girdi adı `x`.
  - `parity(model, onnx_path, X: np.ndarray) -> dict`: `{"max_abs_diff", "argmax_match"}`.
  - `quantize_int8(onnx_path) -> tuple[Path, int]`: `quantize_dynamic(weight_type=QInt8)`. İkinci değer, çıktı grafiğindeki quantize edilmiş düğüm sayısıdır; isminde `Integer` veya `Quant` geçen op'lar sayılır.
  - `benchmark(runner, X, batch_sizes=(1,32,256), threads=(1, os.cpu_count()), warmup=50, iters=1000) -> list[dict]`: satırlar `variant,model,batch,threads,p50_ms,p95_ms,p99_ms,throughput_sps,size_kb,accuracy,macro_f1,int8_quantized_ops,cpu,ort_version`.
  - CLI: `python -m fliot.onnx_bench --results results --scheme a0.1 --seed 0`.
    - Her model için fedavg ve fedprox `model.pt` dosyaları alınır.
    - Çıktı: `results/onnx/{benchmark.csv,parity.json,*.onnx}`.

- [ ] **Step 1: Testleri yaz**

```python
@pytest.mark.parametrize("name,shape", [("mlp", (5, 39)), ("gru", (5, 10, 39))])
def test_parity_random_model(name, shape, tmp_path):
    m = build_model(name).eval(); p = export_onnx(m, name, tmp_path / f"{name}.onnx")
    r = parity(m, p, np.random.randn(*shape).astype(np.float32))
    assert r["max_abs_diff"] < 1e-4 and r["argmax_match"] == 1.0

def test_dynamic_batch(tmp_path):
    p = export_onnx(build_model("gru").eval(), "gru", tmp_path / "g.onnx")
    s = ort.InferenceSession(str(p))
    assert s.run(None, {"x": np.zeros((7, 10, 39), np.float32)})[0].shape == (7, 8)

def test_int8_gru_does_not_crash(tmp_path):   # Review Focus 3
    p = export_onnx(build_model("gru").eval(), "gru", tmp_path / "g.onnx")
    q, n = quantize_int8(p); assert q.exists() and n >= 0

def test_benchmark_row_schema():
    rows = benchmark(lambda x: x, np.zeros((300, 39), np.float32), batch_sizes=(1,), threads=(1,), warmup=1, iters=5)
    assert {"p50_ms", "p95_ms", "throughput_sps"} <= set(rows[0])
```

- [ ] **Step 2:** FAIL. **Step 3:** Yaz. `benchmark` içindeki `runner`, `fn(np.ndarray) -> np.ndarray` imzalı bir fonksiyondur. CLI, PyTorch eager ve ORT oturumları (`intra_op_num_threads=t`) için bu fonksiyonu sarar. **Step 4:** PASS.
- [ ] **Step 5:** Tam tarama bittikten sonra CLI'yi çalıştır. Beklenen: `parity.json` dosyasında tüm FP32 modeller eşiği geçer.
- [ ] **Step 6: Commit.** `feat(onnx): export, parity, INT8 ve CPU benchmark`

### Task 8: Rapor tabloları ve grafikler

**Files:** Create `src/fliot/report_tables.py`. Test `tests/test_report_tables.py`.

**Interfaces:**
- Consumes: `results/**/metrics.csv`, `results/mu_star.json`, `results/onnx/*`, `evidence/s{4,5,6,8}.json`, `data/processed/partitions/*`.
- `evidence/sN.json` şeması (Task 10 yazar): `{"id":"S4","expected":str,"actual":str,"passed":bool,"artifacts":[paths]}`.
- Produces:
  - `scenario_table(results: Path, evidence: Path) -> pd.DataFrame`: sütunlar `id,senaryo,beklenen,gerceklesen,sonuc,kanit`.
    - S1 kuralı: IID'de fedavg, fedprox ve merkezi test macro-F1 ortalamaları arasındaki en büyük fark ≤ 0.02 ise "Geçti".
    - S2 kuralı: a0.1'de iki model için `fedprox − fedavg` farkı (ortalama ± std) ve son 5 tur std'si yazılır. Sonuç "Hipotez tuttu" ya da "Hipotez tutmadı" olur.
    - S3: μ tablosu ve seçilen μ*.
    - `main_results.md`: her (model, strateji, şema) için son tur test accuracy/macro-F1 (ortalama ± std), son 5 tur std'si ve hedefe tur sayısı (merkezi macro-F1 ortalamasının %95'ine ilk ulaşılan tur; ulaşılmadıysa "—").
    - S7: parity eşiği ve INT8 kaybı < 0.01.
    - Kanıt dosyası olmayan senaryo "Koşulmadı" olarak yazılır, kural uydurulmaz.
  - `main()`. Çıktılar:
    - `report/tables/{scenarios.md,main_results.md,mu_sweep.md,onnx.md}`
    - `report/figures/{curves_<model>_<scheme>.png, partition_heatmap_a0.1.png, onnx_latency.png}`
    - Eğrilerde seed'ler üzerinden ortalama ve gölgeli std gösterilir.

- [ ] **Step 1: Testleri yaz.** Sahte `results/` ve `evidence/` dizini kurulur.
  - `test_s1_pass_rule`: fark 0.015 ise Geçti, 0.03 ise Kaldı.
  - `test_rounds_to_target`: macro-F1 dizisi `[0.5, 0.8, 0.96]`, hedef 0.95 → 3; hiç ulaşmıyorsa `None`.
  - `test_missing_evidence_marked_not_run`: S5 kanıtı yoksa `sonuc == "Koşulmadı"`.
  - `test_main_writes_all_tables`.
- [ ] **Step 2:** FAIL. **Step 3:** Yaz. **Step 4:** PASS.
- [ ] **Step 5: Commit.** `feat(report): senaryo tablosu ve grafikler`

### Task 9: Çıkarım servisi

**Files:** Create `deploy/inference/app.py`. Test `tests/test_inference.py`.

**Interfaces:**
- Produces:
  - `validate_payload(body: bytes) -> np.ndarray`: geçersizse `ValueError` fırlatır.
  - Beklenen gövde: `{"features": [[39 float], ...]}`, 1 ≤ n ≤ 1024, tüm değerler sonlu sayı.
  - Sunucu `http.server.ThreadingHTTPServer` üzerinde koşar (stdlib; builder kararı: en az bağımlılık).
  - `POST /predict` cevabı: `200 {"labels":[str], "latency_ms": float}`.
  - Hatalı girdi `400 {"error": str}`, `GET /health` `200` döner.
  - Model yolu `MODEL_PATH` ortam değişkeninden, scaler `SCALER_PATH`'ten okunur. Ham öznitelikler sunucuda ölçeklenir.
  - Servis yalnız MLP ONNX modelini sunar. Satır bazlı çalıştığı için pencere gerektirmez.

- [ ] **Step 1: Testleri yaz**

```python
@pytest.mark.parametrize("body", [b"not json", b'{"x":1}', b'{"features":[[1,2]]}',
    json.dumps({"features": [[float("nan")]*39]}).encode(),
    json.dumps({"features": [["a"]*39]}).encode(),
    json.dumps({"features": [[0.0]*39]*1025}).encode(), b'{"features":[]}'])
def test_bad_payload_rejected(body):          # Review Focus 4
    with pytest.raises(ValueError): validate_payload(body)

def test_good_payload():
    assert validate_payload(json.dumps({"features": [[0.0]*39]*3}).encode()).shape == (3, 39)

def test_server_returns_400_and_stays_up(running_server):  # fixture: test thread'inde sahte ONNX ile sunucu
    assert post(running_server, b"junk").status == 400
    assert get(running_server, "/health").status == 200
```

- [ ] **Step 2:** FAIL. **Step 3:** Yaz. **Step 4:** PASS.
- [ ] **Step 5: Commit.** `feat(inference): girdi doğrulamalı ONNX tahmin servisi`

### Task 10: Docker dağıtımı + demo/kanıt script'i

**Files:**
- Create: `deploy/Dockerfile` (python:3.11-slim, `requirements.txt` + `src/`, `useradd -u 10001 app`, `USER app`)
- Create: `deploy/fw/Dockerfile` (alpine + iptables), `deploy/fw/rules.sh`
- Create: `deploy/certs/gen_certs.sh`, `deploy/docker-compose.yml`, `deploy/docker-compose.insecure.yml` (yalnız S6 karşılaştırması için override)
- Create: `scripts/run_demo.sh`
- Kanıt çıktıları: `evidence/` altında `s4.json, s5.json, s6.json, s8.json`, `*.pcap`, `*.log`

**Interfaces:**
- Consumes: Task 5 uygulaması (`flwr` superlink/supernode komutları), Task 2 `--clients 5` bölmeleri, Task 9 servisi, Task 7 `mlp` ONNX modeli.
- Produces: Task 8 şemasında `evidence/sN.json` dosyaları.

Kararlar:
- **Ağlar:** `edge` (10.10.0.0/24, `internal: true`), `agg` (10.20.0.0/24), `infer` (10.30.0.0/24, `internal: true`). Tüm IP'ler statik, Global Constraints'teki plana göre.
- **fw:** üç ağda `.254` adresini alır. `cap_add: [NET_ADMIN]`, `sysctls: net.ipv4.ip_forward=1`. `rules.sh` şunları kurar:
  - `FORWARD` için varsayılan kural DROP, `ESTABLISHED,RELATED` için ACCEPT.
  - `-s 10.10.0.0/24 -d 10.20.0.10 -p tcp --dport 9092 ACCEPT`
  - `-s 10.10.0.0/24 -d 10.30.0.10 -p tcp --dport 8000 ACCEPT`
  - Geri kalan her şey `LOG --log-prefix "FW-DROP "` sonrası DROP.
- **Rotalar:** supernode, superlink ve inference entrypoint'lerinde karşı zonlara yalnız subnet rotası eklenir (`ip route add 10.20.0.0/24 via 10.10.0.254` gibi). Bu konteynerlere `cap_add: [NET_ADMIN]` verilir. Varsayılan rota değiştirilmez, edge'in internete çıkışı yine yoktur.
  - `shortcut:` NET_ADMIN uygulama konteynerinde de kalıyor; sınırlılıklar bölümüne yazılır.
- **TLS:** `gen_certs.sh`, openssl ile bir CA ve superlink sertifikası üretir. Sertifikanın SAN alanı `DNS:superlink,IP:10.20.0.10` olur. Çıktı `deploy/certs/out/` altına yazılır ve gitignore'dadır.
  - Superlink TLS bayraklarıyla başlar, supernode'lar `--root-certificates` ile bağlanır. Kesin bayraklar sabitlenen flwr sürümünün dokümanından alınır.
- **Node auth:** her supernode için anahtar çifti üretilir. Superlink'e yetkili açık anahtar listesi verilir. Kesin mekanizma flwr sürümüne göre seçilir ve README'ye yazılır.
- **tcpdump:** sidecar `network_mode: "service:superlink"` ile çalışır, `cap_add: [NET_RAW, NET_ADMIN]`. Komut: `tcpdump -i any -w /evidence/fl_<mode>.pcap port 9092`.
- **Güvenli varsayılanlar:** uygulama konteynerlerinde `read_only: true` ve `/tmp` için `tmpfs`, `security_opt: [no-new-privileges:true]`, host'a yalnız `127.0.0.1:9093` (Control API) yayınlanır.

`run_demo.sh` alt komutları (her biri ilgili `evidence/sN.json` dosyasını yazar):
- `up`: sertifikaları üretir ve `docker compose up -d` ile ortamı başlatır.
- `s4`: `flwr run` ile R=6 turluk eğitim başlatır. 2. turdan sonra `docker stop supernode-4 supernode-5` çalıştırır. Superlink logunda 6. turun bittiği görülürse `passed=true`.
- `s5`: sertifikası ve anahtarı olmayan `rogue` supernode'u edge ağında başlatır. 30 sn içinde kayıt olamazsa ve logda ret/hata görülürse `passed=true`.
- `s6`: TLS'li ve `insecure` override'lı birer kısa koşu yapar, iki pcap üretir. HTTP/2 preface dizesi `PRI * HTTP/2.0` insecure pcap'te bulunup TLS pcap'te bulunmazsa `passed=true`. Kontrol `grep -a -c` ile yapılır.
- `s8`: supernode-1'den `/predict`'e 200 istek atılır, p95 gecikmesi hesaplanır. supernode-1'den `curl -m 5 https://1.1.1.1` başarısız olmalı. `iptables -L FORWARD -v` çıktısı ve `FW-DROP` log satırları kaydedilir.
- `down`: ortamı kapatır.

- [ ] **Step 1:** `bash deploy/certs/gen_certs.sh && openssl verify -CAfile deploy/certs/out/ca.crt deploy/certs/out/server.crt`. Beklenen: `OK`.
- [ ] **Step 2:** `docker compose -f deploy/docker-compose.yml config -q`. Beklenen: çıkış kodu 0.
- [ ] **Step 3:** `bash scripts/run_demo.sh up`. Ardından `docker compose ps`: tüm servisler `running` olmalı.
- [ ] **Step 4:** Senaryoları sırayla koş: `s4`, `s5`, `s6`, `s8`. Her `evidence/sN.json` dosyasında `passed` alanı var olmalı. Değeri neyse o kalır, `false` çıkan senaryo zorlanmaz.
- [ ] **Step 5:** `python -m fliot.report_tables`. Beklenen: `scenarios.md` dosyasında S4–S8 "Koşulmadı" olmamalı.
- [ ] **Step 6: Commit.** `feat(deploy): 3 zonlu Docker, iptables fw, TLS, node auth ve demo kanıtları`

### Task 11: README, mimari şema, rapor iskeleti, demo senaryosu

**Files:** Create `README.md`, `docs/architecture.svg`, `report/iskelet.md`, `report/demo_senaryosu.md`.

- [ ] **Step 1: `README.md` (Türkçe).** Bölümler:
  - Ön koşullar
  - Kurulum (`py -3.12 -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt`)
  - Veri hazırlama
  - Tarama
  - ONNX
  - Dağıtık demo
  - Her ayarın nedeni: rubric'in "her ayarın nedeni" kalemi için `docker-compose.yml`'deki güvenlik ayarlarının tablo hâlinde açıklaması
  - Sabitlenen flwr sürümü ve kullanılan TLS/auth bayrakları
- [ ] **Step 2: `docs/architecture.svg`.**
  - İçerik: 3 zon, IP'ler, fw, oklarla trafik akışı (gRPC/TLS :9092, HTTP :8000) ve numaralı 5 güvenlik kontrol noktası.
  - Spec 5.7'deki şema esas alınır, fw eklenir.
- [ ] **Step 3: `report/iskelet.md`.**
  - Rapor bölümleri: Amaç, Tasarım, Uygulama, Bulgular, Sınırlılıklar, Sonuç, Kaynakça.
  - Her bölümün altında madde madde hangi tablo, şekil ya da kanıt dosyasının konacağı yazılır. Metin yazılmaz, metni kullanıcı yazar.
  - Sınırlılıklar maddeleri:
    - merkezi scaler
    - `mean_label_run_length` bulgusu
    - uygulama konteynerinde kalan NET_ADMIN
    - tek laptop CPU'su
    - INT8'e çevrilen op sayısı
  - Kaynakça maddeleri: McMahan 2017, Li 2020, Neto 2023, Flower, ONNX Runtime.
- [ ] **Step 4: `report/demo_senaryosu.md`.**
  - Spec 5.10'daki 10 dakikalık akış, her dakika için çalıştırılacak komutla birlikte yazılır.
  - Yedek video notu: OBS ile `run_demo.sh` akışı kaydedilir.
- [ ] **Step 5: Son doğrulama.** `pytest -q`: tüm testler PASS olmalı. `python -m fliot.report_tables` hatasız çalışmalı.
- [ ] **Step 6: Commit.** `docs: README, mimari şema, rapor iskeleti ve demo senaryosu`
