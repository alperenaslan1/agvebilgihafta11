# fl-iot: CICIoT2023 üzerinde FedAvg ve FedProx, ONNX çıkarımı, 3 zonlu Docker demosu

Proje, IoT saldırı tespiti (8 sınıf) için federated learning stratejilerini karşılaştırır:
FedAvg ve FedProx, merkezi eğitim tabanıyla birlikte; IID ve Dirichlet Non-IID (α ∈ {0.1, 0.5, 1.0}) bölümlemelerde, MLP ve GRU modelleriyle.
Eğitilen MLP, ONNX Runtime ile HTTP üzerinden sunulur. Dağıtık demo, 3 zonlu ve güvenlik kontrol noktalı bir Docker Compose ortamında çalışır.

Mimari şema: [docs/architecture.svg](docs/architecture.svg). Rapor iskeleti: [report/iskelet.md](report/iskelet.md). Demo akışı: [report/demo_senaryosu.md](report/demo_senaryosu.md).

![Mimari](docs/architecture.svg)

## 1. Ön koşullar

| Gereksinim | Neden |
|---|---|
| Windows + Git Bash | `scripts/*.sh` bash ile çalışır; `.venv/Scripts/python` yolu Windows'a göredir |
| Python 3.12 (`py -3.12`) | Sabitlenen paket sürümleri (torch 2.15.0, flwr 1.45.0) bu sürümle denendi |
| Docker Desktop (docker CLI + compose) | Yalnız dağıtık demo (bölüm 6) için |
| `openssl`, `ssh-keygen` (Git for Windows ile gelir) | `deploy/certs/gen_certs.sh` demo CA'sını ve SuperNode anahtarlarını üretir |
| CICIoT2023 `CSV.zip` | Veri kümesi git'e girmez; kullanıcı indirir |

## 2. Kurulum

```bash
py -3.12 -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt && .venv/Scripts/python -m pip install -e . --no-deps
.venv/Scripts/python -m pytest -q
```

- `requirements.txt` sürümleri sabitler (tekrarlanabilirlik). torch CPU tekerleği `--extra-index-url` ile gelir.
- `pip install -e . --no-deps`: `fliot` paketini (src düzeni) bağımlılıkları yeniden çözmeden kurar; sabit sürümler bozulmaz.
- Son komut kurulumu doğrular; tüm testler geçmelidir.

## 3. Veri hazırlama

`CSV.zip` dosyasını açıp `data/raw/CSV/<sınıf>/*.pcap.csv` biçiminde yerleştirin. Bu sürümde 39 öznitelik vardır ve etiket klasör adından gelir (`MERGED_CSV` kullanılmaz).

```bash
.venv/Scripts/python -m fliot.data
.venv/Scripts/python -m fliot.partition --clients 10 --seeds 0 1 2
.venv/Scripts/python -m fliot.partition --clients 5 --seeds 0
```

| Komut | Ne yapar | Neden |
|---|---|---|
| `fliot.data` | 8 sınıflı etiketleme, T=10 / stride=10 pencereler, 0.7/0.1/0.2 tabakalı bölme, `scaler.json`, `data/processed/{train,val,test}.npz` | Bölme pencere düzeyindedir; scaler yalnız train'den hesaplanır (sızıntı yok) |
| `fliot.partition --clients 10 --seeds 0 1 2` | Simülasyon için IID ve α ∈ {0.1, 0.5, 1.0} istemci bölümleri | 3 seed ile ortalama ± std raporlanır |
| `fliot.partition --clients 5 --seeds 0` | Docker demosundaki 5 SuperNode için bölüm (`a0.1_n5_s0`) | Demoda her SuperNode kendi parçasını kullanır |

## 4. Tarama (simülasyon)

```bash
bash scripts/run_sweep.sh --quick   # kısa duman testi, results_quick/ altına yazar
bash scripts/run_sweep.sh           # tam tarama, results/ altına yazar
```

- Sabit ayarlar: R=30 tur, E=2 yerel epoch, batch 256, SGD lr=0.05 momentum=0.9, her turda tüm istemciler katılır, N=10.
- Sıra: merkezi taban (MLP, GRU) → μ taraması {0.001, 0.01, 0.1} (α=0.1, seed 0) → `fliot.select_mu` ile μ* seçimi → ana ızgara (FedAvg ve FedProx, 4 şema, 3 seed).
- μ* **validation macro-F1** ile seçilir, test ile değil.
- Betik yeniden başlatılabilirdir: `model.pt` zaten varsa koşu atlanır. Her koşunun süresi `results/timings.csv`'e yazılır.
- Çıktı: `results/<run_id>/{metrics.csv,config.json,model.pt}` ve `results/mu_star.json`.
- Tarama uzundur (CPU). Çalışırken başka ağır iş başlatmayın; zamanlama ölçümleri gürültülenir.

## 5. ONNX dışa aktarma ve ölçüm

```bash
.venv/Scripts/python -m fliot.onnx_bench --results results --scheme a0.1 --seed 0
```

- FP32 ONNX, PyTorch ile karşılaştırılır (parity): en büyük |Δlogit| < 1e-4 ve argmax uyumu %100 olmalıdır.
- INT8 dinamik nicemleme ayrıca ölçülür. GRU için yalnız son FC başı INT8'e çevrilir; GRU çekirdeği FP32 kalır (bkz. rapor sınırlılıkları).
- Benchmark: 50 ısınma, 1000 yineleme; batch {1, 32, 256}; thread {1, `os.cpu_count()`}.
- Çıktı: `results/onnx/benchmark.csv`, `results/onnx/parity.json`.

Rapor tabloları ve şekilleri:

```bash
.venv/Scripts/python -m fliot.report_tables --results results --evidence evidence --data data/processed --out report
```

Üretilenler: `report/tables/{scenarios,main_results,mu_sweep,onnx}.md` ve `report/figures/*.png`. `scenarios.md`, beklenen/gerçekleşen tablosudur; "gerçekleşen" sütunu ölçülen değerlerden (`results/`, `evidence/sN.json`) otomatik dolar. Girdisi olmayan senaryo "çalıştırılmadı" görünür.

## 6. Dağıtık demo (3 zonlu Docker)

```bash
bash scripts/run_demo.sh up     # sertifikalar, ONNX modeli, compose, SuperNode anahtar kaydı
bash scripts/run_demo.sh s4     # 5 istemciden 2'sini eğitim ortasında durdur
bash scripts/run_demo.sh s5     # yetkisiz ve sertifikasız SuperNode reddi
bash scripts/run_demo.sh s6     # TLS açık ve kapalı pcap karşılaştırması
bash scripts/run_demo.sh s8     # edge→inference tahmini, edge→internet engeli
bash scripts/run_demo.sh down
```

`up` sırasında olanlar: `deploy/certs/gen_certs.sh` demo CA'sını, sunucu sertifikasını ve 5 SuperNode anahtar çiftini `deploy/certs/out/` altına üretir (gitignore'da). `fw`, `superlink`, `fleet-gw`, `tcpdump`, `inference` ayağa kalkar; Control API'nin hazır olması beklenir; 5 açık anahtar `flwr supernode register` ile kaydedilir; ardından 5 SuperNode başlar.

Yönetim komutları ana makineden, yalnız loopback üzerinden gider (`127.0.0.1:9093`). Flower CLI yapılandırması `deploy/certs/out/flwr-home/config.toml` içindedir (`FLWR_HOME`); `~/.flwr` dosyanıza dokunulmaz.

Çıktılar: `evidence/sN.json` (kanıt özeti), `evidence/*.pcap`, `evidence/*.log`, `results_demo/` (demo eğitim çıktısı). Demodan sonra `report_tables` komutunu yeniden çalıştırın.

### 6.1 Mimari ve trafik akışı

| Zon | Alt ağ | Konteynerler | İnternet |
|---|---|---|---|
| edge | 10.10.0.0/24 | supernode-1..5 = 10.10.0.11–15 | yok (varsayılan rota fw, FORWARD DROP) |
| agg | 10.20.0.0/24 | superlink + fleet-gw + tcpdump = 10.20.0.10 | `internal` değil (bkz. sınırlılıklar) |
| infer | 10.30.0.0/24 | inference = 10.30.0.10 | yok (varsayılan rota fw, FORWARD DROP) |

`fw` konteyneri her zonda `.254` adresiyle üç zonu birbirine bağlayan tek yönlendiricidir. 10.20.0.11 (ayrı ServerApp) kullanılmaz; ServerApp, SuperLink içinde alt süreç olarak çalışır.

Trafik akışları:
- SuperNode → fleet-gw `:9092` (HTTPS), fw'den geçer. Yalnız `/v1/fleet/` yolu iletilir.
- SuperNode → inference `:8000` (HTTP), fw'den geçer. Yalnız tahmin isteği.
- Ana makine `127.0.0.1:9093` → fleet-gw `:9093`: `/v1/control/` ve `/health`. `flwr run` ve `flwr supernode register` buradan gider.
- fw'nin FORWARD zinciri: varsayılan DROP; ESTABLISHED/RELATED kabul; edge→10.20.0.10:9092 ve edge→10.30.0.10:8000 kabul; kalan her şey NFLOG ile "FW-DROP" öneki taşıyarak loglanır, sonra düşer.

### 6.2 Güvenlik kontrol noktaları

| # | Kontrol noktası | Nasıl uygulanır | Kanıt |
|---|---|---|---|
| 1 | Şifreli taşıma (TLS) | Demo CA; SuperLink `--ssl-certfile/--ssl-keyfile/--ssl-ca-certfile`, SuperNode `--root-certificates`; fleet-gw TLS sonlandırır | S6 (iki pcap) |
| 2 | SuperNode kimlik doğrulama | SuperLink `--enable-supernode-auth`; yalnız kayıtlı 5 ECDSA anahtarı | S5 |
| 3 | edge ve infer'de internet yok | edge ve infer konteynerlerinin varsayılan rotası fw (`ROUTES=default=…254`); fw FORWARD varsayılanı DROP | S8 (`curl` başarısız) |
| 4 | Zonlar arası en az yetki | fw varsayılan DROP; gateway yol ayrımı; non-root, read-only rootfs, `cap_drop: ALL` | S4, S8 (`iptables -L -v`, FW-DROP) |
| 5 | Girdi doğrulama | Çıkarım API'si JSON şeklini, tipini, satır sayısını ve sonlu değerleri denetler (400) | `tests/test_inference.py`, S8 |

### 6.3 Her ayarın nedeni (`deploy/docker-compose.yml` ve ilgili dosyalar)

| Ayar | Yer | Neden |
|---|---|---|
| `ROUTES: "default=<fw>"` (edge, infer) | compose `environment` | Tüm çıkış fw'den geçer, internet FORWARD DROP ile düşer (kontrol noktası 3). `internal: true` kullanılmadı: Docker'ın internal ağ kuralları edge→fw köprü trafiğini de düşürüyor (canlı testte görüldü) |
| agg `internal` değil | compose ağları | Docker, yayın portunu yalnız internal olmayan ağda açar; `127.0.0.1:9093` bunu gerektirir |
| `ports: 127.0.0.1:9093:9093` | superlink | Control API yalnız ana makine loopback'ine açılır; LAN'a değil |
| `read_only: true` + `tmpfs: [/tmp]` | tüm servisler | Değişmez kök dosya sistemi; yazma yalnız `/tmp` ve açık mount'larda |
| `cap_drop: [ALL]` | tüm servisler | Her servis yalnız gerekeni geri ekler |
| `cap_add: NET_ADMIN, SETUID, SETGID, SETPCAP` | uygulama konteynerleri | `NET_ADMIN` yalnız `ip route` adımı için; sonra `setpriv` ile uid 10001'e geçilir ve capability bounding set boşaltılır (`deploy/bin/entrypoint.sh`) |
| `user: "0"` + entrypoint düşürme | uygulama konteynerleri | Rota eklemek için kısa süre root; servis non-root (10001) çalışır. İmaj varsayılanı `USER app` |
| `security_opt: no-new-privileges` | tüm servisler | setuid ile yetki yükseltmeyi engeller |
| `cap_add: NET_ADMIN, NET_RAW`, `ip_forward=1` | fw | iptables ve NFLOG dinleyicisi; üç zon arasında yönlendirme |
| `ROUTES` ortam değişkeni, varsayılan rota fw | uygulama konteynerleri | Varsayılan rota fw'dir; internete giden paketler fw FORWARD DROP kuralıyla düşer |
| `network_mode: service:superlink` | fleet-gw, tcpdump | Gateway 10.20.0.10'u sahiplenir; tcpdump tüm edge-gateway trafiğini görür |
| nginx-unprivileged (uid 101) | fleet-gw | 1024 üstü portlar capability gerektirmez |
| `restart: unless-stopped` | supernode'lar | SuperLink yeniden başlayınca geri bağlanır; `docker stop` ile (S4) durdurulan düğüm durur |
| `init: true` | uygulama konteynerleri | ServerApp/ClientApp alt süreçlerini toplar, SIGTERM iletir |
| Yalnız gerekli mount'lar | supernode, superlink, gw | SuperNode yalnız `ca.crt` ve kendi anahtarını görür; `ca.key` hiçbir konteynere bağlanmaz |
| `profiles: [rogue]` | rogue-nocert, rogue-nokey | S5 saldırganları `up` ile başlamaz, yalnız `s5` ile |
| tek uygulama imajı `fliot-app:0.1.0` | superlink, supernode, inference | Tek yapı, tek sabit bağımlılık kümesi |

Gateway (`deploy/gw/nginx.conf`) ayarları:

| Ayar | Neden |
|---|---|
| SuperLink yalnız `127.0.0.1:9091` dinler | flwr 1.45'te Fleet, Control ve Runtime tek portta; doğrudan açmak Control API'yi edge'e açar |
| `:9092` yalnız `/v1/fleet/`, kalanı 403 | Edge'den Control ve Runtime erişimi engellenir (kontrol noktası 4) |
| `:9093` yalnız `/v1/control/` ve `/health`, ana makinede yalnız loopback | Yönetim, SuperNode'lardan ayrılır |
| `ssl_protocols TLSv1.2 TLSv1.3` | Eski protokoller kapalı |
| `proxy_ssl_verify on` (CA'ya karşı) | Gateway'den SuperLink'e giden hat da TLS ve doğrulanır |
| `client_max_body_size 256m` | Model ağırlıkları push gövdesinde taşınır |
| `proxy_read_timeout 600s`, `proxy_buffering off` | `flwr run --stream` log akışı |

### 6.4 Sabitlenen Flower sürümü, TLS ve auth bayrakları

Sürüm: `flwr[simulation]==1.45.0` (`requirements.txt`). Bu sürümün davranışı, genel Flower anlatımlarından farklıdır:

- SuperLink tek bir HTTP/1.1 portu sunar. Fleet, Control ve Runtime aynı portu paylaşır; gRPC ve HTTP/2 yoktur. Bu yüzden S6 işaretçisi `POST /v1/fleet/` istek satırıdır.
- SuperLink: `flower-superlink --host 127.0.0.1 --port 9091 --isolation subprocess --disable-runtime-dependency-installation --ssl-certfile /certs/server.crt --ssl-keyfile /certs/server.key --ssl-ca-certfile /certs/ca.crt --enable-supernode-auth` (`deploy/bin/superlink.sh`). Üç TLS bayrağı birlikte zorunludur; `--enable-supernode-auth` TLS gerektirir.
- SuperNode: `flower-supernode --superlink 10.20.0.10:9092 --isolation subprocess --root-certificates /certs/ca.crt --auth-supernode-private-key /certs/node.key --node-config partition-id=<i>` (`deploy/bin/supernode.sh`).
- Anahtar kaydı: `flwr supernode register <anahtar.pub> docker --name supernode-<i>` (Control API üzerinden). Auth açıkken SuperNode kendi kendini kaydedemez. SuperLink veritabanı bellekte olduğundan anahtarlar her `up` komutunda yeniden kaydedilir.
- Açık kaynak Flower'ın Control API'si kimlik doğrulamasızdır. Bu yüzden gateway yol ayrımı ve loopback yayını ek korumadır.
- ServerApp `--isolation subprocess` ile SuperLink içinde çalışır; Runtime API loopback'te kalır.
- SuperLink, tüm SuperNode'ları 127.0.0.1 olarak görür (trafik gateway'den gelir). Düğüm başına kaynak IP, fleet-gw erişim logundadır.
- fw düşürmeleri NFLOG ile loglanır, çünkü çekirdeğin `LOG` hedefi ana makine dışındaki ağ ad alanlarında yazmaz: `docker logs fw | grep FW-DROP`.

## 7. Test senaryoları (S1–S8)

| # | Senaryo | Nasıl üretilir |
|---|---|---|
| S1 | IID: FedAvg, FedProx ve merkezi | `run_sweep.sh` |
| S2 | α=0.1 güçlü Non-IID | `run_sweep.sh` |
| S3 | μ duyarlılığı | `run_sweep.sh` (μ taraması) |
| S4 | 5 istemciden 2'si eğitim ortasında durdurulur | `run_demo.sh s4` |
| S5 | Yetkisiz ve sertifikasız SuperNode | `run_demo.sh s5` |
| S6 | TLS açık ve kapalı pcap | `run_demo.sh s6` |
| S7 | ONNX parity ve INT8 | `fliot.onnx_bench` |
| S8 | edge→inference tahmini, edge→internet engeli | `run_demo.sh s8` |

Beklenen/gerçekleşen tablosu: `report/tables/scenarios.md` (otomatik). Hipotez tutmazsa öyle raporlanır.

## 8. Bilinen sınırlılıklar

- Scaler merkezî (train) üzerinde hesaplanır; istemci başına yerel scaler yoktur.
- Her pcap CSV tek etiketlidir; bu yüzden `mean_label_run_length` anlamsızdır ve zamansal sıra doğrulanmamıştır. GRU pencereleri yalnız dosya içi satır sırasını korur.
- Web (~2.5 bin pencere) ve BruteForce (~1.3 bin pencere) küçük sınıflardır.
- `NET_ADMIN` yalnız rota adımında kullanılır, sonra bırakılır. fw konteyneri ise root + `NET_ADMIN` + `NET_RAW` ile çalışır.
- agg zonu internal değildir (port yayını için); agg'nin internet çıkışı vardır.
- inference konteyneri dışarıya 443/tcp bağlantısı açmaya çalışıyor (ör. 51.132.193.110; kaynağı belirlenmedi, olası kütüphane telemetrisi). fw bunu düşürür ve S8'deki FW-DROP sayısına girer.
- Tüm SuperNode'lar `data/processed` dizininin tamamını bağlar; bölümleme fiziksel değil, indeks dosyasıyladır.
- Her şey tek laptop CPU'sunda çalışır. Tarama geliştirmeyle eşzamanlı koştu; süre ölçümlerinde gürültü vardır.
- GRU INT8'de yalnız son FC başı nicemlenir; GRU çekirdeği FP32'dir.
- μ*, validation üzerinden seçilir.
- Bölme pencere düzeyindedir: aynı yakalama dosyasının komşu pencereleri train, val ve test'e dağılır. Mutlak skorlar iyimser olabilir; FedAvg/FedProx karşılaştırması aynı bölmeyi kullandığı için daha az etkilenir.
- İçinde inf/NaN satır olan pencereler sessizce atılır ve `meta.json`'a sayılmaz; sınıf bazında etkisi raporlanmamıştır.
- S5'te `rogue-nokey` anahtarsızdır (hiç düğüm anahtarı yok); kayıtlı olmayan ama var olan bir anahtarla deneme yapılmadı.
