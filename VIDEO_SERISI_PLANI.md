# Voice Studio — 4 Videoluk YouTube / Eğitim Serisi Örgüsü

> **Proje:** Voice Studio (Açık Kaynak, %100 Yerel Ses Klonlama & TTS Stüdyosu)  
> **GitHub Linki:** `https://github.com/KULLANICI_ADIN/ElectricHuntervoice-studio` *(Repo'yu GitHub'a yükledikten sonra bu linki kendi repo adresinle değiştir.)*  
> **Lisans:** Özel Kaynak Görünür Lisans (LICENSE) · **Geliştirici:** Ömer Faruk Uysal

---

## Seri Haritası (Genel Bakış)

| Video | Başlık Önerisi | Ana Odak | Hedef Süre |
|---|---|---|---|
| **Video 1** | Kendi Bilgisayarında %100 Ücretsiz ve Yerel Ses Klonlama Stüdyosu! (Voice Studio) | Ne işe yarar, nasıl çalışır, nereden indirilir | 6–8 dk |
| **Video 2** | Voice Studio Kurulumu ve 3 Dakikada Kendi Sesini Klonlama | Adım adım kurulum, model indirme, ses klonlama ve üretim | 10–12 dk |
| **Video 3** | Yapay Zeka Ses Klonlamada "Taklit" ile "Gerçek Klon" Arasındaki Fark! | Klon kalitesi, Zero-Shot vs LoRA, SNR/Eval Loss, Geliştir modu | 8–10 dk |
| **Video 4** | 4 Farklı Ses Modeli Karşılaştırması: Hangisi Daha İyi, Hangisini Seçmelisin? | OpenVoice V2, XTTS-v2, OmniVoice, Chatterbox Studio karşılaştırması | 10–12 dk |

---

## Çekim Öncesi Ortak Hazırlık
- Tarayıcıda uygulamanın **Ana Sayfa**, **Ses Klonlama**, **Ses Üretimi**, **Sistem** ve **Teknik & Modeller** sekmelerini önceden açıp kontrol et.
- Demo için 1 adet **temiz** (10–15 sn, sessiz oda) ve 1 adet **gürültülü/kısa** (3–5 sn) ses kaydı hazırla (özellikle Video 2 ve Video 3 için).
- Karşılaştırma için 2–3 cümlelik sabit bir test metni belirle (içinde rakam, vurgu ve `[bekle: 1.5s]` duraklama olsun).

---

# VIDEO 1: Ne İşe Yarar, Nasıl Çalışır, Nereden Kuracağız?

**Hedef:** İzleyiciye projenin ne olduğunu, neden bulut tabanlı ücretli servislere alternatif olduğunu, arka planda nasıl çalıştığını göstermek ve GitHub'dan nasıl erişeceğini anlatmak.

### 1. Giriş / Kanca (00:00 – 00:45)
- **Ne Göster:** Ekranda Voice Studio'nun **Ana Sayfa** arayüzü + kısa bir canlı ses üretimi demosu (örneğin kendi klon sesinle 1 cümle okut).
- **Ne Anlat:**
  - "İnternetteki ücretli, aylık abonelik isteyen ve ses verilerinizi buluta yükleyen ses klonlama araçlarına tamamen yerel, ücretsiz ve açık kaynak bir alternatif geliştirdim."
  - Proje adı: **Voice Studio** (Özel Kaynak Görünür Lisans — ücretsiz ve sınırsız kullanım serbest, %100 kendi bilgisayarında çalışır, internete ses göndermez).

### 2. Ne İşe Yarar? (00:45 – 02:30)
- **Ne Göster:** Sol menüdeki sekmeleri sırayla hızlıca gez (**Ana Sayfa → Ses Klonlama → Ses Üretimi → Sistem → Kılavuz → Teknik & Modeller**).
- **Ne Anlat:**
  - **Metinden Sese (TTS):** Metin yaz veya `.txt` / `.md` dosyası yükle, Türkçe / İngilizce / Almanca ses üret, **WAV veya MP3** olarak indir.
  - **Hazır Sesler:** Hiç kayıt yapmadan Ahmet, Emel gibi 8 hazır sesle anında üretim.
  - **Kendi Sesini Klonlama (Voice Lab):** Mikrofonla kayıt al veya ses dosyası yükle. 10–120 dakikalık uzun kayıtları bile belleği şişirmeden otomatik 10 saniyelik parçalara böler.
  - **Gerçek Duraklama & Türkçe Desteği:** Metnin içine `[bekle: 1.5s]` yazarak gerçek sessizlik ekleme ve Türkçe metin/rakam normalleştirme.
  - **Disk & Depolama Kontrolü:** Üretilen dosyaların boyutunu canlı `MB/GB` olarak görme ve tek tıkla temizleme.

### 3. Arka Planda Nasıl Çalışır? (02:30 – 04:30)
- **Ne Göster:** **Sistem** sayfasındaki Donanım panelini + `README.md` klasör yapısını göster.
- **Ne Anlat:**
  - **Mimari:** Arka planda Python **FastAPI** sunucusu ve **PyTorch** ses motoru, önde hafif HTML/CSS/JS arayüz çalışır.
  - **Akıllı Donanım Algılama:** Uygulama açıldığında bilgisayarındaki **CUDA (NVIDIA GPU)**, **MPS (Apple Silicon)** veya **CPU**'yu otomatik algılar. 6 GB ve altı ekran kartlarında otomatik `float16` ve **Düşük VRAM koruması** devreye girer.
  - **İzole Profil Mimarisi:** Temel model (`models/base/`) salt okunur korunur; oluşturduğun her ses profili kendi izole klasöründe (`models/profiles/`) saklanır, temel modeli bozmaz.
  - **Sürpriz İndirme Yok:** İlk açılışta arkadan gigabaytlarca dosya indirmez; diskindeki veya Hugging Face önbelleğindeki modelleri otomatik algılar.

### 4. Nereden ve Nasıl Kuracağız? (04:30 – 06:00)
- **Ne Göster:** GitHub proje sayfasını aç (`https://github.com/KULLANICI_ADIN/ElectricHuntervoice-studio`), **Code → Download ZIP** ve `git clone` kısmını, `README.md` içindeki gereksinimleri göster.
- **Ne Anlat:**
  - Kurulum linkini açıklamalara bıraktığını söyle.
  - **Tek kritik şart:** Bilgisayarda **Python 3.10 veya 3.11** yüklü olması (3.12+ bazı ek TTS paketlerinde derleme hatası çıkarabiliyor).
  - Kurulumun karmaşık komutlarla değil; Windows'ta tek tıkla **`Baslat.bat`**, Linux/macOS'ta **`./baslat.sh`** ile yapıldığını söyle.

### 5. Kapanış ve 2. Videoya Köprü (06:00 – 06:30)
- **Ne Anlat:** "Bir sonraki videoda sıfırdan kurulumu yapacağız, ilk modelimizi indireceğiz ve kendi sesimizi 3 dakikada klonlayıp ilk seslendirmemizi üreteceğiz."

---

# VIDEO 2: Nasıl Kurulur ve Nasıl Ses Klonlarız?

**Hedef:** Sıfırdan kurulum, Hugging Face ayarları, model indirme, Voice Lab ile ilk ses klonlama ve TTS Studio'da ilk ses üretimini uygulamalı göstermek.

### 1. Giriş (00:00 – 00:30)
- **Ne Anlat:** Bu videoda projeyi bilgisayara kurup ilk modelimizi indireceğiz, kendi sesimizi klonlayacağız ve klonladığımız sesle metin okutacağız.

### 2. Kurulum Adımları (00:30 – 03:00)
- **Ne Göster:** Terminal ve dosya gezgini ekran kaydı.
- **Ne Yap & Anlat:**
  1. **Python kontrolü:** Terminalde `python --version` çalıştır (Python 3.10 veya 3.11 olduğunu göster).
  2. **Projeyi indirme:** GitHub'dan `git clone <GITHUB_LINKI>` veya ZIP indirip klasöre çıkar.
  3. **Başlatma:**
     - Windows: **`Baslat.bat`** dosyasına çift tıkla (sanal ortamı `.venv` ve gerekli paketleri otomatik kurar, boş port bulup tarayıcıyı otomatik açar).
     - Linux / macOS: `chmod +x baslat.sh && ./baslat.sh` komutunu göster.
  4. Uygulamanın tarayıcıda açıldığını göster.

### 3. İlk Ayarlar ve Model İndirme (03:00 – 05:30)
- **Ne Göster:** **Sistem → Hugging Face & Ortam Ayarları** ve **Model Seçimi** penceresi.
- **Ne Yap & Anlat:**
  1. **(Opsiyonel ama çok faydalı):** **Sistem** sekmesine gir.
     - İndirme hız limiti veya kopma yaşamamak için `huggingface.co/settings/tokens` üzerinden ücretsiz `Read` token (`HF_TOKEN`) alıp buraya yapıştırabileceğini göster (maskeli saklanır, Git'e girmez).
     - C diski doluysa **Model Önbellek Klasörü (`HF_HUB_CACHE`)** kısmına `D:\hf_cache` gibi başka bir disk verilebileceğini göster.
  2. **Model Seçimi** ekranını aç, **OmniVoice** (`Orta 2`) modelini seç ve **İndir ve Başlat** butonuna bas.
  3. **Canlı İndirme Telemetrisi (SSE):** Dosya sayısı, yüzde (`%`), anlık hız (`MB/s`) ve kalan süre (`ETA`) göstergesini, istenirse iptal/yeniden deneme yapılabildiğini vurgula.

### 4. Ses Klonlama — Voice Lab (05:30 – 08:30)
- **Ne Göster:** **Ses Klonlama** sekmesi.
- **Ne Yap & Anlat:**
  1. **Yeni** modunu seç; profile bir ad ver, cinsiyet ve dil seç.
  2. **İki yöntem:**
     - **Mikrofonla Kayıt:** `Kayıt` butonuna bas, sessiz ortamda 10–15 saniye doğal konuş, `Durdur`a bas.
     - **Ses Dosyası Yükleme:** `WAV / MP3 / M4A / WEBM` sürükle-bırak. (Uzun bir ses kaydıysa uygulamanın otomatik 10'ar saniyelik temiz parçalara böldüğünü söyle.)
  3. **Otomatik Ön İşleme & Kalite Rozeti:** Baş/son sessizliklerin kırpıldığını, düşük SNR'da gürültü azaltma uygulandığını ve ekranda çıkan kalite rozetini (`İyi` / `Orta` / `Yetersiz`) göster.
  4. **Kaydet** butonuna basıp profili oluştur.
  5. **Geliştir Modu (Kısa dokunuş):** Mevcut bir profile daha temiz yeni örnekler ekleyerek klon kalitesini artırmayı (`Geliştir`) göster.

### 5. İlk Ses Üretimi — TTS Studio (08:30 – 10:30)
- **Ne Göster:** **Ses Üretimi** sekmesi.
- **Ne Yap & Anlat:**
  1. **Profil** listesinden az önce oluşturduğun kendi ses profilini seç.
  2. Test metnini yaz, araya **Duraklama** ekle (`[bekle: 1.5s]`).
  3. **Hız (`speed`: 0.9–1.1)** ve **Tonlama (`temperature`: 0.0 tutarlı, 0.3–0.6 daha ifadeli)** ayarlarını kısaca açıkla.
  4. **Üret** butonuna bas → dalga formundan dinlet → **WAV / MP3** olarak indir.

### 6. Kapanış ve 3. Videoya Köprü (10:30 – 11:00)
- **Ne Anlat:** "Sesimizi klonladık! Peki bu ürettiğimiz ses gerçekten 'klon' mu yoksa sadece 'taklit' mi? Bir sonraki videoda kalite farklarını ve gerçek klona nasıl yaklaşacağımızı inceleyeceğiz."

---

# VIDEO 3: Modeller ve Ses Klonlarımızın Kalitesi (Taklit ile Gerçek Klon Arası)

**Hedef:** İzleyiciye sadece "klonladım oldu" demek yerine, ses kalitesini belirleyen faktörleri, **Zero-Shot Taklit** ile **Gerçek Klon (LoRA / Eğitim)** arasındaki farkı uygulamalı dinleterek anlatmak.

### 1. Giriş / Soru (00:00 – 00:45)
- **Ne Anlat:**
  - "5 saniyelik bir kayıtla sesinizi klonladığınızda ilk anda çok şaşırıyorsunuz ama uzun bir paragraf okuttuğunuzda 'bir şeyler eksik, sanki beni taklit eden başka biri gibi' hissediyorsunuz. Neden?"
  - Bu videoda **Taklit** ile **Gerçek Klon** arasındaki 4 aşamayı ve kaliteyi nasıl ölçtüğümüzü anlatacağız.

### 2. Taklitten Gerçek Klona 4 Aşama (00:45 – 04:00)
- **Ne Göster:** **Ana Sayfa** veya **Teknik & Modeller** sayfasındaki **"Taklitten Gerçek Ses Klonuna: Yolun % Kaçındasın?"** bölümünü ekrana getir.
- **Ne Anlat (4 Aşama):**
  1. **Aşama 1 — Taklit (Zero-Shot):**
     - 3–15 saniyelik referans sesle anında tını yakalar.
     - *Artısı:* Hızlıdır, eğitim gerektirmez.
     - *Eksisi:* Tonlama, vurgu ve telaffuz cümleden cümleye dalgalanabilir.
  2. **Aşama 2 — İlk LoRA (Başlangıç Adaptasyonu):**
     - %5–10 Eval Loss düşüşü ile ses rengi oturmaya başlar.
     - *Eksisi:* Uzun metinlerde hâlâ baz modele kayma görülebilir.
  3. **Aşama 3 — Güçlü Klon (Akıcı Benzerlik):**
     - %15–25 loss düşüşü, **SNR ≥ 25 dB** temiz kayıtlar ve konuşmacı benzerliği (Cosine) **≥ 0.80**.
     - Artık uzun metinlerde bile tutarlı ve akıcı konuşma verir.
  4. **Aşama 4 — Gerçek Klon (Ayırt Edilemez Seviye):**
     - Farklı duygu ve vurgularla **60+ dakika** temiz veri, benzerlik **≥ 0.88** ve **kör A/B testinde** gerçek insan sesinden ayırt edilememe.

### 3. Kaliteyi Ne Bozar, Ne İyileştirir? (04:00 – 06:00)
- **Ne Göster:** **Kılavuz → Kayıt & Klonlama** sekmesi + **Ses Klonlama** kalite rozetleri (`İyi` / `Orta` / `Yetersiz`).
- **Ne Anlat:**
  - **Kayıt ortamı:** Yankısız/sessiz oda, klima ve bilgisayar fanı kapalı, mikrofona 15–20 cm mesafe, tek konuşmacı, arka plan müziği yok.
  - **Ölçüt tuzağı (Önemli teknik not):**
    - "8-codebook ses modellerinde Eval Loss hiçbir zaman 0'a inmez."
    - Train Loss çok düşüp Eval Loss yükselmeye başlarsa bu **ezberleme (overfit)** demektir; ses bozulur.
    - Gerçek başarıyı **3 şey birlikte** kanıtlar: **% Loss düşüşü + Konuşmacı Benzerliği + Kör A/B Kulak Testi**.

### 4. Canlı Dinleme ve Karşılaştırma Testi (06:00 – 08:30)
- **Ne Yap & Göster:** Aynı metni 3 farklı kalitedeki profille üretip izleyicilere sırayla dinlet:
  1. **Örnek A (Zayıf/Gürültülü kayıt — `Yetersiz`/`Orta`):** Kısa ve gürültülü 4 sn kayıtla üretilen ses.
  2. **Örnek B (Temiz kayıt + `Geliştir` modu — `İyi`):** Temiz 12 sn kayıt + ekstra örneklerle güçlendirilmiş profil (`+Δ` puan artışını ekranda göster).
  3. **Örnek C (Eğitilmiş Yerel Model / LoRA varsa):** `Yerel Model` sekmesinden eklenen eğitilmiş profille üretilen ses.
- **Ne Anlat:** İzleyiciye "Aralarındaki farkı duyabiliyor musunuz?" diye sor; özellikle tonlama, nefes ve kelime sonlarındaki doğallığı vurgula.

### 5. Kapanış ve 4. Videoya Köprü (08:30 – 09:00)
- **Ne Anlat:** "Kayıt kalitesi işin yarısı, diğer yarısı ise doğru modeli seçmek. Son videoda Voice Studio içindeki 4 modeli tek tek kıyaslayacağız: Hangisi rakamları daha iyi okuyor, hangisi 4 GB ekran kartında sorunsuz çalışıyor, hangisini seçmelisin?"

---

# VIDEO 4: Modeller ve Özellikleri — Hangisi Daha İyi, Hangi Modeli Seçmeli?

**Hedef:** Uygulamadaki 4 modeli teknik karneleriyle (puan, VRAM, boyut, hız/RTF, mimari) kıyaslamak; "Düşük VRAM uyarısı" ve "Ek paket gerekir" kavramlarını açıklamak ve izleyiciye donanımına göre net seçim rehberi sunmak.

### 1. Giriş (00:00 – 00:40)
- **Ne Göster:** **Model Seçimi** ekranı (4 kart yan yana) ve **Teknik & Modeller** sayfası.
- **Ne Anlat:** "Voice Studio tek bir modele bağlı değil; 4 farklı seviyede model destekliyor. Ama en yüksek puanlı model her zaman senin bilgisayarın için en doğru model olmayabilir."

### 2. 4 Modelin Teknik Karnesi ve Karşılaştırması (00:40 – 05:00)
- **Ne Göster:** Ekranda **Teknik & Modeller** tablosunu ve her modelin kartını sırayla göster.

| Seviye | Model | Boyut | Parametre / Mimari | Üretim VRAM | Genel Puan | Alt Puanlar (Rakam / Telaffuz / Doğallık) | Hız (RTF) |
|---|---|---|---|---|---|---|---|
| **Zayıf** | **OpenVoice V2 Lite** (`myshell-ai/OpenVoiceV2`) | 0.13 GB | 82M · ToneColorConverter + VITS | ~1–2 GB | **74/100** | 72 / 78 / 71 | ~0.15x (Çok Hızlı) |
| **Orta 1** | **XTTS-v2 Multilingual** (`tts-hub/XTTS-v2`) | 2.09 GB | 467M · GPT-2 + HiFi-GAN | ~3–4 GB | **84/100** | 82 / 86 / 84 | ~0.45x (Hızlı) |
| **Orta 2** | **OmniVoice** (`k2-fsa/OmniVoice`) | 3.27 GB | 617M · Qwen3-0.6B + Higgs Audio V2 | ~3–5 GB | **91/100** | 73 / **98** / 93 | ~0.40x (Hızlı) |
| **İleri** | **Chatterbox Studio** (`ResembleAI/chatterbox`) | 13.87 GB | 500M · Llama-0.5B + Flow Matching | ~8–12 GB | **94/100** | **91** / 95 / **96** | ~0.65x (Orta) |

- **Her modelde neyi vurgula:**
  - **OpenVoice V2 Lite:** Sadece 130 MB! Çok eski veya 2 GB VRAM'li bilgisayarlarda hızlı test için ideal ama doğallık puanı diğerlerinin gerisinde.
  - **XTTS-v2 Multilingual:** Yılların klasik ve dengeli çok dilli modeli. Rakam okuma (82) konusunda dengeli, 4 GB VRAM'de rahat.
  - **OmniVoice:** **Bu projenin varsayılan ve ek paket istemeden hazır çalışan yıldızı.** Telaffuzda **98/100**, doğallıkta **93/100** ile 4–6 GB ekran kartlarında alabileceğin en yüksek kalite. (Zayıf yanı olan rakam okumayı da projenin Türkçe metin normalleştirme katmanı telafi ediyor.)
  - **Chatterbox Studio:** En yüksek genel puan (**94/100**), en yüksek doğallık (**96**) ve rakam okuma (**91**). Ama **13.87 GB** disk ve minimum **8 GB VRAM** (üretimde 8–12 GB) ister.

### 3. Hangi Model Hangisinden Neden İyi? (05:00 – 06:30)
- **Ne Anlat:**
  - **En Hızlı / En Hafif:** OpenVoice V2 Lite (`0.13 GB`, `RTF ~0.15x`).
  - **En İyi Telaffuz ve 4–6 GB VRAM Fiyat/Performans Kralı:** **OmniVoice** (`98` telaffuz, varsayılan kurulu).
  - **En Dengeli Çok Dilli Klasik:** **XTTS-v2** (`84` puan, 4 GB VRAM dostu).
  - **En Yüksek Stüdyo Doğallığı ve Rakam Okuma:** **Chatterbox Studio** (`96` doğallık, `91` rakam — güçlü GPU şart).

### 4. "Düşük VRAM Uyarısı" ve "Ek Paket Gerekir" Ne Demek? (06:30 – 08:00)
- **Ne Göster:** 4 GB RTX 3050 gibi bir kartta Chatterbox Studio kartındaki **"Düşük VRAM uyarısı"** rozetini ve **Kılavuz → Anahtar & Kurulum** bölümünü göster.
- **Ne Anlat:**
  - **Düşük VRAM uyarısı:** Ekran kartının toplam VRAM'i modelin minimum gereksiniminden düşükse (örneğin 4 GB kartta 8 GB isteyen Chatterbox) uyarı çıkar. GPU'da **Out of Memory** hatası verebilir; CPU'ya alınırsa çalışır ama çok yavaşlar.
  - **Ek paket gerekir:** **OmniVoice** projede doğrudan kurulu gelir; diğer katalog modelleri (OpenVoice, XTTS-v2, Chatterbox) ayrı Python runtime paketlerine ihtiyaç duyar (`Kılavuz` sekmesinde komutları mevcuttur).

### 5. Karar Rehberi: Hangi Modeli Seçmelisin? (08:00 – 09:30)
- **Ekrana yansıtılacak net özet tablo:**
  - **"Ekran kartım yok / 2 GB VRAM / sadece hızlı test yapacağım"** → **OpenVoice V2 Lite** (veya CPU modunda hafif kullanım).
  - **"4–6 GB ekran kartım var (RTX 3050 / 3060 Laptop / GTX 1660 vb.), hemen en iyi Türkçe telaffuzu istiyorum"** → **OmniVoice (Önerilen)**.
  - **"4 GB kartta çok dilli klasik bir alternatif denemek istiyorum"** → **XTTS-v2 Multilingual**.
  - **"8–12+ GB VRAM'li güçlü ekran kartım var (RTX 3060 12GB, 4070, 4080, 4090), en yüksek stüdyo kalitesini istiyorum"** → **Chatterbox Studio**.

### 6. Seri Kapanışı (09:30 – 10:00)
- **Ne Anlat:**
  - Projenin kaynak görünür ve ücretsiz kullanıma açık olduğunu (değiştirme/fork için yazılı izin gerektiğini), GitHub'dan yıldız (Star) vererek destek olabileceklerini hatırlat.
  - Açıklamadaki linkleri (GitHub reposu + serinin diğer 3 videosu) işaret ederek veda et.
