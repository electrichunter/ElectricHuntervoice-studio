# EHvoice (BETA)

> **Kurulum ve Tanıtım Videosu (YouTube):** [https://www.youtube.com/watch?v=qN2xSHFwns4](https://www.youtube.com/watch?v=qN2xSHFwns4)
>
> [![EHvoice (BETA) Kurulum ve Tanıtım Videosu](https://img.youtube.com/vi/qN2xSHFwns4/maxresdefault.jpg)](https://www.youtube.com/watch?v=qN2xSHFwns4)

Kaynak görünür (Source-Available), %100 yerel çalışan ses klonlama, metin okuma (TTS) ve ses deşifre (ASR) stüdyosu.  
Geliştirici: **Ömer Faruk Uysal (ElectricHunter)** · [ouysal155@gmail.com](mailto:ouysal155@gmail.com)

## Özellikler

- **4 Seviyeli Model Seçici:** `Zayıf` (`OpenVoice V2 Lite`), `Orta 1` (`XTTS-v2`), `Orta 2` (`k2-fsa/OmniVoice`), `İleri` (`Chatterbox Studio`). İlk açılışta otomatik indirme yapmaz; yerel ve önbellekteki modelleri algılar, tek tıkla silme destekler.
- **Canlı İndirme Telemetrisi (SSE):** Gerçek `huggingface_hub` bayt/dosya ilerlemesi (`X / Y`, `%`, `MB/s`, `ETA`), iptal ve yeniden deneme.
- **İzole LoRA Profil Mimarisi:** Temel model (`models/base/omni_model_v1/`) salt okunur korunur; her yeni profil kendi `models/profiles/<ad>_v<sürüm>/` klasöründe `adapter.safetensors` ve `config.json` ile saklanır.
- **Ses Klonlama (Voice Lab):** Dosya yükleme (10–120 dk kayıtları otomatik 10 sn parçalara böler) veya mikrofon kaydı, otomatik ön işleme, kalite göstergesi (`İyi` / `Orta` / `Yetersiz`) ve **Geliştir** modu.
- **Ses Üretimi (TTS Studio):** TR / EN / DE, modele özel sabitlenmiş hazır sesler, Türkçe metin normalleştirme, sessizlik koruması (otomatik yeniden deneme) ve `[bekle: 1.5s]` gerçek sessizlik duraklamaları.
- **Arayüzden Ortam Ayarları:** `HF_TOKEN` (maskeli), `HF_HUB_CACHE` ve Windows symlink uyarısı ayarlarını doğrudan **Sistem** sayfasından kaydedin (`settings.json` Git'e girmez).
- **Depolama & Kılavuz:** Tam yerel `outputs/` yolu, canlı `MB`/`GB` kullanımı, tekil/toplu silme, 3 dilli (`TR`/`EN`/`DE`) kılavuz ve **Teknik & Modeller** inceleyici sayfası.
- **Otomatik Donanım Algılama:** `CUDA` / `MPS` / `CPU`. `≤ 6 GB` VRAM'de otomatik `float16` ve `low_vram`.

## Klasör Yapısı

```text
voice-studio/
├── backend/              # FastAPI sunucusu, TTS motoru, ses işleme ve model yönetimi
├── frontend/             # HTML/CSS/JS arayüz ve i18n (tr, en, de)
├── models/
│   ├── base/             # Salt okunur temel model alanı (Git dışı)
│   └── profiles/         # İzole kullanıcı profilleri (Git dışı)
├── outputs/              # Üretilen WAV/MP3 dosyaları (Git dışı)
├── voices/               # Eski profil uyumluluk klasörü (Git dışı)
├── temp/                 # Geçici yükleme alanı (Git dışı)
├── tests/                # Birim, API ve statik kalite testleri
├── Baslat.bat            # Windows başlatıcı
├── baslat.sh             # Linux / macOS başlatıcı
├── run.py                # Otomatik port ve tarayıcı açıcı
├── requirements.txt      # Python bağımlılıkları
├── LICENSE               # Özel Kaynak Görünür Lisans (Custom Source-Available)
└── README.md
```

## Hızlı Başlangıç

- **Gerekli Python Sürümü:** **Python 3.10 veya 3.11** (önerilen: `Python 3.11`; `3.12+` bazı ek TTS paketlerinde derleme hatası çıkarabilir).
- **Windows:** `Baslat.bat` dosyasını çift tıklayın.
- **Linux / macOS:**

```bash
chmod +x baslat.sh
./baslat.sh
```

## Hugging Face Access Token (Read-Only) Kurulumu

Model indirmeleri anonim olarak da yapılabilir; ancak Hugging Face kimlik doğrulamasız indirmelerde hız kısıtlaması (`429 Rate Limit`) veya zaman aşımı uygulayabilir. Ücretsiz bir **Read-Only Access Token** ekleyerek tüm TTS ve ASR modellerini kesintisiz ve daha hızlı indirebilirsiniz.

### 1. Hugging Face'den Read-Only Token Alma
1. [huggingface.co](https://huggingface.co) üzerinde ücretsiz hesap açıp giriş yapın.
2. Sağ üst profil simgesi → **Settings** → sol menüden **Access Tokens** ([huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)) sayfasını açın.
3. **+ Create new token** butonuna tıklayın.
4. **Token type** kısmında:
   - Üstten doğrudan **`Read`** sekmesini seçin **veya**
   - **`Fine-grained`** sekmesindeyseniz **Presets** altından **`Read-Only`** (*Download models and datasets*) seçeneğine tıklayın.
   - *(Güvenlik için `Write` veya `Full Access` seçmeyin; model indirmek için yalnızca okuma yetkisi yeterlidir.)*
5. **Token name** alanına hatırlatıcı bir isim yazın (ör. `ehvoice-read`) ve **Create token** butonuna basın.
6. Ekranda yalnızca bir kez gösterilen **`hf_...`** ile başlayan anahtarı kopyalayın.

### 2. EHvoice Ayarlarına Kaydetme (Ortam Değişkeni Gerekmez)
1. EHvoice arayüzünde sol menüden **Sistem** sayfasına girin.
2. **Hugging Face Access Token & Ortam Ayarları** kartındaki **Hugging Face Access Token (Read-Only · HF_TOKEN)** kutusuna `hf_...` anahtarınızı yapıştırın *(isterseniz yanındaki **Göster / Gizle** butonuyla kontrol edebilirsiniz)*.
3. İsterseniz aynı karttan:
   - **Model Önbellek Klasörü (`HF_HUB_CACHE`)** alanına `D:\hf_cache` gibi başka bir disk yolu verebilir,
   - **Windows Symlink Uyarısını Gizle** seçeneğini **Açık** yapabilirsiniz.
4. **Kaydet** butonuna basın.

### Güvenlik ve Gizlilik
- Anahtarınız yalnızca kendi bilgisayarınızdaki `settings.json` dosyasına kaydedilir (`.gitignore` içinde olduğu için Git'e kesinlikle gönderilmez).
- Kaydettikten sonra arayüzde maskeli (`hf_a••••1234`) olarak gösterilir, yeniden başlatma gerekmeden anında tüm indirmelerde kullanılır ve **Anahtarı Sil** butonuyla tek tıkla kaldırılabilir.

## Modeller

| Seviye | Model | Repo | Tahmini Boyut | Klonlama VRAM | Üretim VRAM | Min. Kayıt |
|---|---|---|---|---|---|---|
| Zayıf | OpenVoice V2 Lite | `myshell-ai/OpenVoiceV2` | 0.13 GB | ~1–2 GB | ~1–2 GB | 3 sn |
| Orta 1 | XTTS-v2 Multilingual | `tts-hub/XTTS-v2` | 2.09 GB | ~2–4 GB | ~3–4 GB | 6 sn |
| Orta 2 | OmniVoice | `k2-fsa/OmniVoice` | 3.27 GB | ~3–4 GB | ~3–5 GB | 3 sn |
| İleri | Chatterbox Studio | `ResembleAI/chatterbox` | 13.87 GB | ~6–8 GB | ~8–12 GB | 6 sn |

## Testler

```bash
python tests/check_static.py
python tests/test_units.py
python tests/test_api.py
```

## Lisans

**Özel Kaynak Görünür Lisans (Custom Source-Available)** — Kullanım serbest, değiştirme / fork / yeniden dağıtım telif sahibinin yazılı iznine veya e-posta onayına tabidir. Detaylar için bkz. [LICENSE](LICENSE).
