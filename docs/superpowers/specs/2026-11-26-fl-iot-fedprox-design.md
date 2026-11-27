# Tasarım: Non-IID IoT Trafiğinde FedAvg vs FedProx + ONNX Çıkarım Ölçümü


## 1. Bağlam ve amaç (neden)

Ders projesi. Değerlendirme rubric'i 5 kalemden oluşuyor (kullanıcının verdiği hâliyle):

1. **Mimari şema:** bölgeler, IP planı, trafik akışı, güvenlik kontrol noktaları, tasarım gerekçesi.
2. **Yapılandırma:** tekrarlanabilir komutlar/ekran görüntüleri, her ayarın nedeni, güvenli varsayılanlar.
3. **Test ve ölçüm:** en az 5 senaryo, beklenen/gerçekleşen tablosu, sayısal ölçümler, kanıt (log, pcap, çıktı).
4. **Rapor (6–8 sayfa):** amaç, tasarım, uygulama, bulgular, sınırlılıklar, sonuç, kaynakça.
5. **Demo (10 dk):** canlı ya da kayıtlı, süre kontrollü, soru-cevap.

Bilimsel soru: IoT saldırı trafiği istemcilere Non-IID dağıldığında FedProx, FedAvg'a göre doğruluk, macro-F1 ve yakınsama kararlılığında fayda sağlıyor mu? Eğitilen modellerin laptop CPU'da ONNX ile çıkarım maliyeti nedir?

Rubric altyapı ve kanıt odaklı. Bu yüzden FL yalnızca tek süreçte simüle edilmeyecek. Ağ üzerinden, zonlara ayrılmış ve TLS'li bir dağıtık kurulumla da gösterilecek.

## 2. Hedefler / hedef dışı / başarısızlık sayılanlar

**Hedefler**
- CICIoT2023 üzerinde MLP ve GRU için FedAvg ve FedProx kıyası. Değişkenler: Dirichlet α ∈ {0.1, 0.5, 1.0} ve IID. Her konfigürasyon 3 tohumla (seed) koşar, ortalama ± std raporlanır.
- Referans olarak merkezi (centralized) eğitim üst sınırı.
- ONNX export ve doğruluk eşliği (parity) kontrolü. Laptop CPU'da PyTorch, ONNX FP32 ve ONNX INT8 gecikme/throughput/boyut kıyası.
- Docker Compose ile 3 zonlu dağıtık FL demosu: TLS, SuperNode kimlik doğrulaması, pcap ve log kanıtı.
- En az 5 test senaryosu. Beklenen/gerçekleşen tablosu repodan otomatik üretilir.
- Rapor ve demo için gereken tüm grafik ve tabloların tek komutla yeniden üretilmesi.

**Hedef dışı**
- GPU, Raspberry Pi ya da gerçek uç cihaz ölçümü. Ölçüm sadece laptop CPU'da yapılır.
- Diferansiyel gizlilik, secure aggregation, Byzantine dayanıklılık.
- 34 sınıflı ince taneli sınıflandırma.
- Kubernetes ya da bulut dağıtımı.
- Gerçek zamanlı canlı paket yakalamadan öznitelik çıkarımı. Çıkarım servisi hazır öznitelik vektörü alır.

**Başarısızlık sayılanlar (teknik olarak çalışsa bile)**
- Sonuçların tekrar üretilememesi. Sabit seed, sabitlenmiş sürümler ve tek komutluk script zorunlu.
- FedProx'un "daha iyi çıktığı" gibi beklentinin sonuçlara zorla yazılması. Gerçekleşen değer neyse o raporlanır.
- Test kümesine veri sızıntısı: scaler ve pencereleme yalnız train verisiyle kurulur.
- Demonun 10 dakikayı aşması veya canlı ortamda kırılması. Kayıtlı yedek video şart.

## 3. Kısıtlar

- **Donanım:** Windows 11 laptop, 16 GB RAM, yalnız CPU.
- **Docker:** şu an kurulu değil. WSL2 ve Docker Desktop kurulumu kullanıcı adımıdır (yönetici yetkisi ve lisans onayı gerekir).
- **Veri:** CICIoT2023 UNB/CIC sitesinden kullanıcı tarafından indirilir. Ham veri ~39M satır. Alt örnekleme şart.
- **Süre/kapsam:** ders projesi. Tam deney taraması bir gecede (≤ ~8 saat CPU) bitmeli.

## 4. Değerlendirilen yaklaşımlar

| Yaklaşım | Artı | Eksi | Karar |
|---|---|---|---|
| **A. Hibrit (Flower):** taramalar Flower simulation'da, aynı `ClientApp`/`ServerApp` kodu Docker Compose ile dağıtık | Hızlı tarama; rubric'in altyapı/kanıt kalemleri gerçek ağ trafiğiyle karşılanır; tek kod tabanı | Docker kurulumu gerekir; Flower deployment sürüm hassas | **Seçildi (kullanıcı)** |
| B. Tüm deneyler Docker'da | En gerçekçi | Saatlerce süren koşular, RAM sınırı, az deney | Elendi |
| C. Yalnız simülasyon | En hızlı | Mimari/IP/pcap kalemleri boş kalır | Elendi |

## 5. Karar verilen tasarım

### 5.1 Teknoloji (benim kararım)
- **Çalışma ortamı:** tüm geliştirme ve deneyler WSL2 Ubuntu içinde yapılır. Script'ler bash ile yazılır.
  - Gerekçe: Docker Desktop zaten WSL2 istiyor. Flower simulation'ın (Ray) yerel Windows desteği sınırlı.
- Python 3.11, PyTorch (CPU), `flwr[simulation]` (deployment için superlink/supernode).
- `onnx`, `onnxruntime`, `onnxruntime.quantization`.
- `scikit-learn`, `pandas`, `pyarrow`, `matplotlib`, `pytest`.
- Sürümler `requirements.txt` içinde sabitlenir.

### 5.2 Veri (CICIoT2023)
- **Etiket:** 7 saldırı grubu + Benign = **8 sınıf** (DDoS, DoS, Recon, Web-based, Brute Force, Spoofing, Mirai, Benign).
  - Benim kararım. 34 sınıfta nadir sınıflar Non-IID bölmede istemcilere hiç düşmüyor. İkili (binary) etiket ise algoritma farkını göstermeye fazla kolay.
- **Alt örnekleme:** sınıf başına en fazla ~150k satır, tabakalı. Az örnekli sınıfların (Web, BruteForce) tamamı alınır. Hedef toplam ~1M satır.
  - Sonuç Parquet olarak `data/processed/` altına yazılır.
- **Bölme:** %70 train, %10 validation, %20 merkezi global test (tabakalı, seed sabit). Test kümesi istemcilere hiç dağıtılmaz.
  - **Benim kararım:** μ ve diğer seçimler validation üzerinde yapılır. Test yalnız son raporlama içindir, böylece sızıntı olmaz.
- **Örnek birimi = pencere (benim kararım):**
  - Önce her kaynak CSV dosyası içinde, örtüşmeyen (stride=T=10) ardışık satır pencereleri kurulur.
  - Alt örnekleme, train/val/test bölmesi ve Dirichlet dağıtımı bundan sonra pencere düzeyinde yapılır.
  - GRU pencerenin tamamını görür, MLP aynı penceredeki satırları tek tek görür.
  - Böylece iki model aynı test pencerelerini kullanır ve hiçbir pencere bölme sınırını aşmaz.
- **Ölçekleme:** `StandardScaler` yalnız train verisiyle fit edilir.
  - `shortcut:` scaler merkezi fit ediliyor; gerçek FL'de federated istatistik gerekir. Raporun sınırlılıklar bölümüne yazılır.
- **GRU girdisi:** pencere (T=10, 39). Pencere etiketi son satırın etiketidir.
  - **Risk:** CSV satırlarının zaman sıralı olup olmadığı veri adımında doğrulanmalı.
  - Satırlar sıralı değilse GRU yine aynı pencerelerle eğitilir. Raporda "zamansal sıra garanti değil" sınırlılığı olarak açıkça yazılır.

### 5.3 Non-IID bölme
- Train kümesi **N=10 istemciye** Dirichlet(α) etiket dağılımıyla bölünür: α ∈ {0.1, 0.5, 1.0}. IID baz çizgisi de koşar.
- Her bölme seed'e bağlıdır. İstemci başına sınıf histogramı ısı haritası olarak rapora girer.

### 5.4 Modeller
- **MLP:** 39 → 128 → 64 → 8, ReLU, dropout 0.2.
- **GRU:** girdi (T=10, 39), 1 katman, hidden 64, son gizli durum → Linear → 8.

### 5.5 FL eğitimi
- **Strateji:** Flower `FedAvg` ve `FedProx`. FedProx'ta proximal terim (μ/2‖w−w_global‖²) istemcinin loss'una eklenir.
- **Hiperparametreler:** R=30 tur, tüm istemciler her turda katılır, yerel E=2 epoch, batch 256, SGD lr=0.05, momentum 0.9.
- **μ taraması:** {0.001, 0.01, 0.1}, yalnız α=0.1 ve MLP üzerinde, 1 seed. En iyi μ ana ızgarada kullanılır.
- **Ana ızgara:** 2 model × {FedAvg, FedProx(μ*)} × 4 bölme × 3 seed = 48 koşu. Merkezi baz çizgi: 2 model × 3 seed.
- **Metrikler:**
  - Tur başına global test accuracy ve macro-F1.
  - Son tur değerleri.
  - Hedefe tur sayısı: merkezi macro-F1'in %95'ine ulaşılan tur.
  - Son 5 turdaki std (kararlılık).
- **Çıktılar:** her koşu `results/<run_id>/metrics.csv` ve `config.json` yazar.
- **Süre kontrolü:** R, E ya da satır sayısı süreye göre düşürülebilir (bkz. bölüm 6). Değişiklik raporda belirtilir.

### 5.6 ONNX çıkarım ölçümü (laptop CPU)
- **Export:** ana ızgaradaki en iyi FedProx ve FedAvg global modelleri (α=0.1, seed 0) `torch.onnx.export` ile dinamik batch eksenli olarak dışa aktarılır.
- **Parity:** aynı test örneklerinde PyTorch ve ONNX FP32 için max |Δlogit| < 1e-4 ve argmax %100 aynı olmalı.
- **INT8:** `quantize_dynamic` ile üretilir. Doğruluk ve macro-F1 kaybı ölçülür.
- **Benchmark:**
  - Varyantlar: PyTorch eager, ONNX FP32, ONNX INT8.
  - Batch boyutları: {1, 32, 256}.
  - Thread sayısı: {1, tüm çekirdekler}.
  - 50 ısınma ve 1000 ölçüm iterasyonu.
  - Raporlanan: p50/p95/p99 gecikme, throughput (örnek/s), model dosya boyutu.
  - CPU modeli ve ORT sürümü sonuç dosyasına yazılır.

### 5.7 Dağıtık demo mimarisi (Docker Compose)

```
                 ┌──────────── agg-zone 10.20.0.0/24 ────────────┐
                 │ superlink 10.20.0.10  (Fleet API :9092, TLS)  │
                 │ serverapp 10.20.0.11  (yalnız superlink'e)    │
                 │ tcpdump sidecar (superlink netns) → pcap      │
                 └───────────────▲───────────────────────────────┘
                                 │ gRPC/TLS :9092 (tek açık kapı)
 ┌──────── edge-zone 10.10.0.0/24 (rota fw, internet yok) ───────┐
 │ supernode-1..5  10.10.0.11–15   (kendi Dirichlet parçası)      │
 └───────────────────────────┬────────────────────────────────────┘
                             │ HTTP :8000 (yalnız tahmin isteği)
 ┌──────── infer-zone 10.30.0.0/24 ───────────────────────────────┐
 │ inference 10.30.0.10  (ONNX Runtime + küçük HTTP API)          │
 └────────────────────────────────────────────────────────────────┘
```

- **Zon ayrımı, router/firewall konteyneri ile (benim kararım):**
  - Docker ağları port filtreleyemez. Bu yüzden 3 zonun hepsine bağlı küçük bir `fw` konteyneri (alpine + iptables, `NET_ADMIN`) kurulur. IP adresi her zonda `.1` olur.
  - `FORWARD` için varsayılan kural DROP. İzin verilenler yalnız edge→superlink:9092/tcp ve edge→inference:8000/tcp. Diğer her şey düşürülür ve loglanır.
  - Diğer konteynerler entrypoint'te varsayılan rotayı `fw`'ye çevirir. Bunun için `NET_ADMIN` yalnız rota adımında gerekir.
  - edge-zone'un internete çıkışı yoktur.
  - Kanıt olarak S8'de `iptables -L -v` sayaçları ve DROP log satırları kullanılır.
  - Gerekçe: 4 numaralı kontrol noktası etiket olarak kalmaz, gerçekten uygulanır.
- **Güvenlik kontrol noktaları:**
  - (1) SuperLink–SuperNode trafiği TLS ile şifrelenir. Sertifikalar demo CA'sından script ile üretilir.
  - (2) SuperNode kimlik doğrulaması: yetkisiz düğüm reddedilir.
  - (3) edge ve infer zonlarında internete çıkış yok: varsayılan rota fw, FORWARD DROP. (Uygulama notu: `internal: true` canlı testte edge→fw trafiğini de düşürdüğü için kullanılmadı.)
  - (4) Zonlar arasında yalnız gerekli portlar erişilebilir. Konteynerler non-root kullanıcıyla ve mümkün olanlar read-only dosya sistemiyle çalışır.
  - (5) Çıkarım API'si girdi şeklini ve tipini doğrular.
- **Kanıt:** pcap dosyaları ve konteyner logları `evidence/` altında toplanır.
- **Sürüm notu:** Flower deployment komutları, port numaraları ve auth bayrakları sürüme göre değişir. Builder sabitlediği sürümün dokümanına göre doğrular.

### 5.8 Test senaryoları (≥5; beklenen/gerçekleşen tablosu otomatik)

| # | Senaryo | Beklenen | Kanıt |
|---|---|---|---|
| S1 | IID: FedAvg vs FedProx vs merkezi | Üçü arasında macro-F1 farkı ≤ ~2 puan | metrics.csv, grafik |
| S2 | α=0.1 güçlü Non-IID | FedAvg düşer; FedProx eşit veya daha iyi, daha kararlı (hipotez) | eğri + son 5 tur std |
| S3 | μ duyarlılığı | Çok büyük μ yakınsamayı yavaşlatır; orta μ en iyi | μ tablosu |
| S4 | Docker: 5 istemciden 2'si eğitim ortasında durdurulur | Eğitim kalan istemcilerle sürer, hata vermez | superlink logu |
| S5 | Yetkisiz / sertifikasız SuperNode | Bağlantı reddedilir | log + pcap (başarısız handshake) |
| S6 | TLS açık vs kapalı pcap | TLS kapalıyken HTTP/1.1 `POST /v1/fleet/` istekleri düz metin görünür; TLS'de görünmez | 2 pcap + Wireshark görüntüsü |
| S7 | ONNX parity + INT8 | FP32 birebir aynı; INT8 kaybı < 1 puan, gecikme düşer | benchmark.csv |
| S8 | edge→inference tahmin isteği; edge→internet denemesi | Tahmin döner (p95 ölçülür); internet erişimi başarısız | curl çıktısı, log |

"Gerçekleşen" sütunu, ölçülen değerden script ile doldurulur. Hipotez tutmazsa öyle raporlanır.

### 5.9 Repo yapısı ve tekrarlanabilirlik
```
fl-iot/
  data/raw|processed/        (gitignore)
  src/fliot/  data.py  partition.py  models.py  client_app.py  server_app.py
              centralized.py  onnx_bench.py  report_tables.py
  deploy/  docker-compose.yml  Dockerfile  certs/gen_certs.sh  inference/
  scripts/  run_sweep.sh  run_demo.sh
  tests/   (partition, model shape, onnx parity, proximal term)
  results/  evidence/  report/  docs/superpowers/specs/
```
- Her komut README'de gerekçesiyle yer alır.
- Rubric'in "Yapılandırma" kalemi için README ve ekran görüntüleri kullanılır.

### 5.10 Teslim edilecekler
- **Rapor dili ve yazımı (kullanıcının kararı):** rapor ve README Türkçe olacak.
  - Builder şunları üretir: rubric bölümlerine göre bir rapor iskeleti (başlıklar ve her bölüme girecek kanıt/şekil listesi), tüm grafikler, tablolar, beklenen/gerçekleşen tablosu ve kaynakça listesi.
  - Rapor metnini kullanıcı yazar.
  - README komutlarını ve gerekçelerini builder yazar. Rubric'in "Yapılandırma" kalemi bunu gerektiriyor.
- Kod ve README.
- Mimari şema (draw.io/SVG).
- 6–8 sayfalık rapor. Bölümler: amaç, tasarım, uygulama, bulgular, sınırlılıklar, sonuç, kaynakça. Kaynakçada McMahan 2017, Li 2020 (FedProx), Neto 2023 (CICIoT2023), Flower ve ONNX Runtime yer alır.
- 10 dakikalık demo senaryosu ve kayıtlı yedek video.
- **Demo akışı:**
  - 1 dk: mimari
  - 2 dk: compose ayağa kalkar, TLS ve zonlar
  - 3 dk: canlı birkaç turluk FL + istemci düşürme
  - 2 dk: yetkisiz düğüm reddi + pcap
  - 2 dk: ONNX tahmin + benchmark sonuçları

> **Uygulama notu (2026-11-27):** Kullanıcının indirdiği CICIoT2023 `CSV.zip` sürümünde 39 öznitelik var ve etiket klasör adından geliyor. Bu yüzden 46 olan her yer 39'a çevrildi; veri pcap başına dosyalarda olduğu için GRU pencereleri dosya içi sırayı korur.

## 6. Builder'a bırakılanlar
- Kesin Flower sürümü ve buna uygun deployment komutları/bayrakları.
- Çıkarım API'si için FastAPI ya da stdlib seçimi (en az bağımlılık tercih edilir).
- Süre aşılırsa R, E ve satır sayısının düşürülmesi. Değişiklik raporda belirtilir.
- Grafik stilleri ve rapor şablonu (Word/LaTeX).

## 7. Doğrulama (uçtan uca)
1. `pytest`:
   - Dirichlet bölmede satır kaybı yok ve tekrar yok.
   - Model çıktı şekilleri doğru.
   - μ=0'da FedProx loss'u FedAvg loss'una eşit.
   - ONNX parity sağlanıyor.
2. `scripts/run_sweep.sh --quick`: 2 tur ve küçük veriyle tüm hattın dakikalar içinde koştuğu görülür.
3. Tam tarama, ardından `report_tables.py`: grafikler ve beklenen/gerçekleşen tablosu üretilir.
4. `scripts/run_demo.sh`: S4–S6 ve S8 elle tetiklenir, `evidence/` dolar.
5. Benchmark CSV'si ve parity çıktısı kontrol edilir.
