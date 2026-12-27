# EHvoice (BETA) — 4 Bölümlük Video Serisi Planı

> **Proje:** **EHvoice (BETA)** — %100 Yerel Ses Klonlama, Metin Okuma (TTS) & Ses Deşifre (ASR) Stüdyosu  
> **Geliştirici:** Ömer Faruk Uysal (**ElectricHunter**) · `ouysal155@gmail.com`  
> **GitHub:** `https://github.com/electrichunter/ElectricHuntervoice-studio`  
> **Lisans:** Özel Kaynak Görünür Lisans (`LICENSE`) — *Ücretsiz & sınırsız kullanım serbest; değiştirme/fork/dağıtım yazılı izne tabidir.*

---

## Seri Haritası

| Bölüm | Video Konusu | Ana Kazanım | Süre |
| :---: | :--- | :--- | :---: |
| **Bölüm 1** | **EHvoice Nedir? Ne İşe Yarar & Nasıl Çalışır?** | Mimari, gizlilik, 4 katmanlı kalite hattı, GitHub indirme | 6–8 dk |
| **Bölüm 2** | **Sıfırdan Kurulum, Ses Deşifre & İlk Ses Klonlama** | Tek tık kurulum, ayarlar, deşifre, klonlama ve ilk üretim | 10–12 dk |
| **Bölüm 3** | **Ses Klonu Kalitesi: Taklit mi, Gerçek Klon mu?** | Zero-Shot vs LoRA, SNR / Eval Loss, canlı A/B testi | 8–10 dk |
| **Bölüm 4** | **4 TTS + 3 ASR Modeli: Hangisini Seçmelisin?** | Puanlar, VRAM/hız kıyası ve donanıma göre net seçim rehberi | 10–12 dk |

---

## Sistemin Büyük Resmi

```mermaid
flowchart LR
    A["1. Ses Kaynağı<br/>(.wav / .mp3 / Mikrofon)"] --> B["2. Ön Temizlik<br/>Gürültü + VAD + -20 LUFS"]
    B --> C["3. Ses Deşifre (ASR)<br/>Metin + Onay Kapısı"]
    C --> D["4. Ses Klonu / Profil<br/>İzole LoRA Klasörü"]
    D --> E["5. Ses Üretimi (TTS)<br/>Metin Norm. + Stüdyo DSP"]
```

---

<br>

# BÖLÜM 1 — EHvoice Nedir? Ne İşe Yarar, Nasıl Çalışır?

> **Bu bölümde izleyici ne öğrenecek?**  
> Bulut/abonelik isteyen araçlara karşı neden %100 yerel çalışan **EHvoice** geliştirildi, arka planda nasıl çalışıyor ve GitHub'dan nasıl indirilir?

### Video Akışı

| Zaman | Ekranda Ne Gösterilecek? | Ne Anlatılacak? |
| :---: | :--- | :--- |
| **00:00 – 00:45** | **Ana Sayfa** + 1 cümle canlı klon demosu | Ücretli ve sesi buluta gönderen araçlara karşı %100 yerel, ücretsiz **EHvoice (BETA)** tanıtımı. |
| **00:45 – 02:30** | Sol menü turu *(Ana Sayfa → Ses Klonlama → Ses Üretimi → Ses Deşifre → Sistem)* | Metin okuma (TR/EN/DE), 8 hazır ses, kendi sesini klonlama, ayrı **Ses Deşifre** sayfası (`.txt` / `.srt`), `[bekle: 1.5s]` gerçek duraklama ve WAV/MP3 çıktı. |
| **02:30 – 04:30** | **Sistem** sayfası (Donanım + Özellik Anahtarları) | **FastAPI + PyTorch** mimarisi, otomatik NVIDIA GPU / CPU algılama, **≤ 6 GB VRAM koruması** (ASR ve TTS aynı anda GPU'da tutulmaz) ve Ayarlar'dan tek tıkla aç/kapa yapılabilen **8 özellik anahtarı**. |
| **04:30 – 06:00** | **GitHub** repo sayfası + `README.md` | Nereden indirilir (`git clone` / ZIP), **Python 3.10–3.11** gereksinimi, Windows'ta tek tık **`Baslat.bat`**, Linux/macOS'ta **`./baslat.sh`**. |
| **06:00 – 06:30** | Kapanış & 2. Bölüm tanıtımı | "Sonraki bölümde sıfırdan kurup 3 dakikada ilk sesimizi klonluyoruz." |

---

<br>

# BÖLÜM 2 — Nasıl Kurulur, Ses Deşifre ve İlk Ses Klonlama

> **Bu bölümde izleyici ne öğrenecek?**  
> Projeyi kurma, uygulama içi **Sistem** ayarlarından `HF_TOKEN` ekleme, ilk modeli indirme, **Ses Deşifre** + **Ses Klonlama** ile profil oluşturma ve ilk seslendirmeyi alma.

### Video Akışı

| Zaman | Ekranda Ne Gösterilecek? | Ne Yapılacak & Anlatılacak? |
| :---: | :--- | :--- |
| **00:00 – 00:30** | Giriş | Sıfırdan kurulum ve ilk ses klonlama hedefi. |
| **00:30 – 02:30** | Terminal + Proje klasörü | 1) `python --version` (3.10 / 3.11 kontrolü)  <br> 2) GitHub'dan indir  <br> 3) **`Baslat.bat`** çift tıkla (sanal ortam ve paketler otomatik kurulur, tarayıcı açılır). |
| **02:30 – 04:30** | **Sistem → Hugging Face & Ortam Ayarları** + **Model Seçimi** | Windows ayarlarıyla uğraşmadan doğrudan **Sistem** sayfasından ücretsiz `HF_TOKEN` (Read) ve istenirse `D:\hf_cache` kaydetme. Ardından **OmniVoice** seçip canlı indirme ekranını (`%`, `MB/s`, `ETA`) gösterme. |
| **04:30 – 07:30** | **Ses Klonlama** (3 Adımlı Akış) | **1. Sesini Ekle:** Mikrofonla 10–15 sn konuş veya dosya yükle (uzun kayıtlar otomatik 10 sn parçalara bölünür; ön temizleme + `-20 dB LUFS` uygulanır).  <br> **2. Deşifre Et & Onayla:** ASR metni ön-doldurur, hatalı parçaları işaretler; kullanıcı kontrol edip onaylamadan kaydetmez.  <br> **3. Kaydet / Geliştir:** Profil izole klasöre kaydedilir, **Geliştir** moduyla `+Δ` kalite artışı gösterilir. |
| **07:30 – 09:00** | **Ses Deşifre** sayfası (Bonus tur) | `.wav` / `.mp3` / mikrofon → yazılı metin, `.txt`/`.srt` indirme, mevcut ses profiliyle otomatik **% benzerlik eşleşmesi** ve tek tıkla Stüdyo'ya gönderme. |
| **09:00 – 11:00** | **Ses Üretimi (TTS Studio)** | Klon sesi seç, metin + `[bekle: 1.5s]` ekle, Hız/Tonlama ayarla, **Metin Norm. + Stüdyo DSP** aktifken üret ve **WAV / MP3** indir. |

---

<br>

# BÖLÜM 3 — Ses Klonlarının Kalitesi: Taklit ile Gerçek Klon Arası

> **Bu bölümde izleyici ne öğrenecek?**  
> 10 saniyelik bir "taklit" ile gerçekten ayırt edilemeyen bir "gerçek ses klonu" arasındaki fark nedir? Kalite nasıl ölçülür ve nasıl yükseltilir?

### Taklitten Gerçek Klona 4 Aşama

| Aşama | Seviye | Gereken Veri | Eval Loss | Karakteristik Özellik |
| :---: | :--- | :---: | :---: | :--- |
| **%0–35** | **1. Taklit (Zero-Shot)** | 6–15 sn | ~3.9+ | Anında tını yakalar; uzun cümlelerde tonlama ve telaffuz dalgalanabilir. |
| **%35–65** | **2. İlk LoRA** | 2–10 dk | ~3.6–3.9 | %5–10 loss düşüşü ile ses rengi oturmaya başlar; uzun metinde baz modele kayma olabilir. |
| **%65–85** | **3. Güçlü Klon** | 15–45 dk | ~3.2–3.6 | %15–25 loss düşüşü, **SNR ≥ 25 dB**, benzerlik **≥ 0.80**; akıcı ve tutarlı konuşma. |
| **%85–100** | **4. Gerçek Klon** | 60+ dk | ≤ 3.0–3.2 | Farklı duygu/vurgularla temiz veri, benzerlik **≥ 0.88**, **kör A/B testinde** ayırt edilememe. |

### Video Akışı

| Zaman | Ekranda Ne Gösterilecek? | Ne Anlatılacak? |
| :---: | :--- | :--- |
| **00:00 – 01:00** | Giriş sorusu | "5 saniyelik kayıt neden ilk cümlede harika ama uzun metinde robotikleşiyor?" |
| **01:00 – 04:00** | **Ana Sayfa** 4 aşama kartları + **Teknik & Modeller** | Yukarıdaki 4 aşamanın sade anlatımı. **Önemli kural:** *Eval Loss asla 0'a inmez; aşırı düşük Train Loss + yükselen Eval Loss ezberleme (overfit) belirtisidir.* |
| **04:00 – 06:00** | **Sistem → Kalite Boru Hattı** + **Kılavuz** | Kaliteyi belirleyen 4 katman (Gürültü temizleme, VAD kırpma, `-20 LUFS`, Stüdyo DSP) ve sessiz/yankısız kayıt kuralları. |
| **06:00 – 08:30** | **Canlı Dinleme (A/B/C Testi)** | Aynı metni sırayla dinlet:  <br> **A)** 4 sn gürültülü kayıt (`Yetersiz`)  <br> **B)** 12 sn temiz kayıt + **Geliştir** modu (`İyi`, `+Δ` artış)  <br> **C)** Eğitilmiş yerel LoRA profili. |
| **08:30 – 09:00** | Kapanış & 4. Bölüm tanıtımı | "Kayıt kalitesi tamam; peki hangi yapay zekâ modelini seçmelisin?" |

---

<br>

# BÖLÜM 4 — Modeller ve Özellikleri: Hangi Modeli Seçmelisin?

> **Bu bölümde izleyici ne öğrenecek?**  
> EHvoice içindeki **4 TTS (Konuşma)** ve **3 ASR (Deşifre)** modelinin puanları, VRAM ihtiyacı, hızı ve kendi bilgisayarına en uygun modelin hangisi olduğu.

### 1. Ses Üretim Modelleri (TTS) Karşılaştırması

| Seviye | Model | Disk | Üretim VRAM | Genel Puan | Rakam / Telaffuz / Doğallık | Hız (RTF) | Öne Çıkan Yönü |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Zayıf** | **OpenVoice V2 Lite** | 0.13 GB | ~1–2 GB | **74/100** | 72 / 78 / 71 | ~0.15x | En hafif & en hızlı test modeli |
| **Orta 1** | **XTTS-v2 Multilingual** | 2.09 GB | ~3–4 GB | **84/100** | 82 / 86 / 84 | ~0.45x | Dengeli klasik çok dilli model |
| **Orta 2** | **OmniVoice** *(Varsayılan)* | 3.27 GB | ~3–5 GB | **91/100** | 73 / **98** / 93 | ~0.40x | **4–6 GB GPU kralı**, ek paket istemez |
| **İleri** | **Chatterbox Studio** | 13.87 GB | ~8–12 GB | **94/100** | **91** / 95 / **96** | ~0.65x | En yüksek stüdyo doğallığı (≥ 8 GB VRAM) |

### 2. Ses Deşifre Modelleri (ASR) Karşılaştırması

| Model | Disk | Bellek İhtiyacı | Hız | Doğruluk | En İyi Kullanım |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CrisperWhisper 2** *(Varsayılan)* | 2.88 GB | ~2–3.5 GB | Hızlı | Çok Yüksek | Duraksama & konuşma hataları dahil hassas deşifre |
| **Faster-Whisper Small** | 0.45 GB | ~1–2 GB | Çok Hızlı | Yüksek | Düşük bellekli / kararlı hibrit CPU-GPU seçeneği |
| **Parakeet-TDT-0.6B-v3** | 5.34 GB | ~2.5–4 GB | Ultra Hızlı | Çok Yüksek | Noktalama, büyük harf & zaman damgalı hızlı deşifre (25 dil) |

### 3. Donanıma Göre Net Seçim Rehberi

| Bilgisayarın / İhtiyacın | Önerilen TTS Modeli | Önerilen ASR Modeli |
| :--- | :--- | :--- |
| **Ekran kartı yok / 2 GB VRAM / Hızlı deneme** | **OpenVoice V2 Lite** | **Faster-Whisper Small** |
| **4–6 GB VRAM (RTX 3050 / 3060 Laptop / GTX 1660)** | **OmniVoice** *(En dengeli)* | **CrisperWhisper 2** *(veya hazır Whisper Turbo)* |
| **8–12+ GB VRAM (RTX 3060 12GB / 4070 / 4080 / 4090)** | **Chatterbox Studio** | **Parakeet-TDT-0.6B-v3** / **CrisperWhisper 2** |

### Video Akışı

| Zaman | Ekranda Ne Gösterilecek? | Ne Anlatılacak? |
| :---: | :--- | :--- |
| **00:00 – 00:45** | **Model Seçimi** penceresi | "En yüksek puanlı model her zaman senin bilgisayarın için en iyi model değildir." |
| **00:45 – 04:30** | **Teknik & Modeller** tablosu + 4 TTS kartı | 4 TTS modelini puan, mimari, disk boyutu ve hız (RTF) açısından kıyasla. OmniVoice'in 98 telaffuz puanı + projenin Türkçe metin normalizasyonuyla rakam okuma avantajını vurgula. |
| **04:30 – 06:30** | **Ses Deşifre** sayfası + 3 ASR kartı | 3 ASR modelinin farkları ve ≤ 6 GB VRAM'de **ASR + TTS bellek koruması** (4 GB RTX 3050'de OOM olmadan çalışma). |
| **06:30 – 08:00** | "Düşük VRAM uyarısı" & "Ek paket gerekir" ekranı | 4 GB kartta 8 GB isteyen model seçilirse ne olur? GPU vs CPU farkı ve ek Python paketleri. |
| **08:00 – 09:30** | **Donanıma Göre Seçim Rehberi** tablosu | İzleyiciye donanımına göre tek cümlelik net tavsiye + GitHub Star çağrısı ile seri kapanışı. |
