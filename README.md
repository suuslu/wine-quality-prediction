Wine Quality Prediction
Maltepe Üniversitesi – Software Engineering
Data Mining Course – Final Project
Group 7 | Ekim–Aralık 2026
Proje Hakkında
Bu projede UCI Wine Quality Dataset kullanılarak şarapların 11 fizikokimyasal özelliğinden orijinal kalite sınıfları tahmin edildi. Red ve white wine verileri ayrı modellenerek üç sınıflandırma algoritması uygulandı:
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
Algoritmalar aynı eğitim/test örnekleri üzerinde, tüm 11 özellik ve ANOVA ile seçilen 5 özellik kullanılarak karşılaştırıldı. KNN için ayrıca ölçeklenmiş ve ölçeklenmemiş girdiler değerlendirildi. İki veri seti üzerinde toplam 16 model konfigürasyonu (4 Decision Tree, 8 KNN ve 4 Random Forest) değerlendirildi.

Literatür incelemesi raporda yer alıyor. Önceki çalışmaların farklı veri setleri, hedef tanımları ve metrikler kullanabildiği dikkate alınarak sonuçlar yorumlanmalıdır.
Dataset
UCI Wine Quality Dataset:
https://archive.ics.uci.edu/dataset/186/wine+quality
Dataset	Ham kayıt	Kaldırılan duplicate	Temiz kayıt	Eğitim	Test
Red Wine	1,599	240	1,359	1,087	272
White Wine	4,898	937	3,961	3,168	793


Her iki dataset içerisinde 11 input feature ve quality isimli bir target variable bulunuyor; toplam sütun sayısı 12. Eksik değer yok. Orijinal kalite etiketleri korunuyor: red wine için 3–8 arasında 6 sınıf, white wine için 3–9 arasında 7 sınıf.

Orijinal CSV dosyaları data/ altında korunuyor. Duplicate temizliği bellekte, eğitim/test ayrımından önce yapılıyor. Aykırı değerler analiz ediliyor ancak kaldırılmıyor.
Kullanılan Araçlar ve Ortam
- Python 3.11 (Random Forest deney kaydında doğrulanan sürüm: 3.11.18)
- Visual Studio Code
- Git & GitHub
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
Proje için ayrı bir virtual environment kullanıldı. requirements.txt dosyasındaki temel paket sürümleri:
Paket	Sürüm
NumPy	2.0.2
pandas	2.3.3
scikit-learn	1.6.1
SciPy	1.13.1
Matplotlib	3.9.4
Seaborn	0.13.2


Tüm bağımlılıklar ve sabitlenmiş sürümleri [requirements.txt](requirements.txt) içerisinde bulunuyor. RF çalıştırmasının ortam, parametre ve veri bilgileri [random_forest_run.json](results/tables/random_forest/random_forest_aligned/random_forest_run.json) dosyasında kayıtlı.

Rapor Microsoft Word ile hazırlandı; kodlar Git ve GitHub üzerinden ortak şekilde geliştirildi.
Proje Klasör Yapısı
wine-quality-prediction/
├── data/
│   ├── winequality-red.csv
│   ├── winequality-white.csv
│   └── winequality.names
├── src/
│   ├── dataset_overview.py
│   ├── quality_distribution.py
│   ├── eda.py
│   ├── feature_selection.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   ├── knn.py
│   └── evaluation.py
├── results/
│   ├── figures/
│   │   ├── decision_tree/
│   │   ├── eda/
│   │   ├── evaluation/
│   │   ├── feature_selection/
│   │   ├── knn/
│   │   ├── quality_distribution/
│   │   └── random_forest/
│   │       └── random_forest_aligned/
│   └── tables/
│       ├── decision_tree/
│       ├── eda/
│       ├── feature_selection/
│       ├── knn/
│       └── random_forest/
│           └── random_forest_aligned/
├── reports/
├── requirements.txt
├── .gitignore
└── README.md

- data/: Dataset dosyaları
- src/: Python kodları
- results/figures/: Oluşturduğumuz grafikler
- results/tables/: Analiz ve karşılaştırma tabloları
- reports/: Word raporu ve yardımcı rapor metinleri
- requirements.txt: Kullanılan Python kütüphaneleri ve sürümleri
Preprocessing ve değerlendirme adımları model scriptlerinin içerisinde uygulanıyor.
Kurulum
Git ve Python 3.11 kurulu olmalı. Mevcut sonuçlarla karşılaştırma için Python 3.11.18 ve requirements.txt sürümleri esas alınmalıdır.
1. Repository'yi Clone Etme
GitHub davetini kabul ettikten sonra terminalde:
git clone https://github.com/suuslu/wine-quality-prediction.git
cd wine-quality-prediction
Ardından proje klasörünü VS Code üzerinden açabilirsiniz.
2. Virtual Environment Oluşturma
Herkes kendi bilgisayarında virtual environment oluşturmalı. Önceden Python 3.9 ile oluşturulan bir ortam, Python 3.11 yüklenince kendiliğinden güncellenmez; bu durumda 3.11 ile yeni bir ortam oluşturulmalıdır. Aşağıdaki .venv adı yeni kurulum içindir; mevcut eski ortamı korumak için yeni ortama farklı bir ad verilebilir.

macOS / Linux:
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
Windows (PowerShell):
py -3.11 --version
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
3. Kütüphaneleri Yükleme
Gerekli kütüphanelerin listesi requirements.txt dosyasında hazır.
python -m pip install -r requirements.txt
4. Kurulumu Kontrol Etme
python --version
python -m pip check
python src/dataset_overview.py
python --version aktif ortamda Python 3.11.x göstermeli. pip check, kurulu paketlerin bağımlılık uyumunu kontrol eder.

Aşağıdaki çıktıları alıyorsanız dataset doğru şekilde okunuyor demektir:
Red Wine Dataset: (1599, 12)
White Wine Dataset: (4898, 12)
Analizleri ve Modelleri Çalıştırma
Aktif Python 3.11 ortamında, repository kök klasöründen:
python src/dataset_overview.py
python src/quality_distribution.py
python src/eda.py
python src/feature_selection.py --k 5
python src/decision_tree.py
python src/knn.py
python src/random_forest.py --run-name reproduction_01
- dataset_overview.py ham verinin yapısını ve özetlerini terminale yazdırır.
- quality_distribution.py ham verinin kalite dağılımlarını çizer; eda.py duplicate temizliği sonrası dağılımları ve diğer EDA çıktılarını üretir.
- feature_selection.py tam eğitim kümelerinin ANOVA sıralamalarını üretir. Model scriptleri kendi seçim adımlarını pipeline içerisinde öğrenir; bu komutu önce çalıştırmak model eğitimi için zorunlu değildir.
- Decision Tree, KNN, EDA ve feature selection komutları ilgili results/ dosyalarını yeniden yazar.
- RF örneği sonuçlarını results/tables/random_forest/reproduction_01/ ve results/figures/random_forest/reproduction_01/ altına kaydeder. Her tekrar için kullanılmamış bir --run-name seçilmelidir; kod dolu bir çıktı klasörünün üzerine yazmaz. Parametre ayarı varsayılan olarak açıktır.
Raporla karşılaştırılan mevcut RF çıktıları random_forest_aligned/ klasöründedir. RF çıktıları ayrı bir konuma da alınabilir:
python src/random_forest.py --output-dir /tmp/wine-quality-results --run-name verification_01
Karşılaştırma Grafiklerini Oluşturma
python src/evaluation.py
Bu script mevcut Decision Tree, KNN ve random_forest_aligned/ altındaki Random Forest sonuç tablolarını okur. Modelleri yeniden eğitmeden 16 konfigürasyonun test Accuracy ve Macro F1 değerlerini karşılaştırır ve results/figures/evaluation/ altında iki PNG grafik üretir. Depoda kayıtlı mevcut sonuçlardan grafik üretmek için önceki model eğitim komutlarını çalıştırmak gerekmez. Yeni bir RF deneyinin ayrı bir --run-name ile üretilen sonuçları, mevcut karşılaştırma grafiklerine otomatik olarak dahil edilmez.

Grafikleri klasöre yeniden üretmek Word raporundaki gömülü resimleri otomatik güncellemez; değişen görseller rapora ayrıca eklenmelidir.
İş Bölümü
Project Management & Repository Integration
- Proje ortamının hazırlanması
- Dataset'in ilk incelemesinin yapılması
- İlk veri incelemesi ve ham quality distribution scriptlerinin hazırlanması
- Ortak deney koşullarının belirlenmesi
- Kod tutarlılığının kontrolü ve düzenlenmesi
- Model sonuçlarının karşılaştırılması
- Görev dağılımının ve repository iş akışının düzenlenmesi
- Kodların birleştirilmesi; Word raporunun bütünleştirilmesi, kontrolü ve düzenlenmesi
- Karşılaştırma grafiklerinin, Discussion ve Conclusion bölümlerinin hazırlanması
- Proje sunumunun hazırlanması
Sorumlu: Ayşe Su Uslu

Dosyalar: src/dataset_overview.py, src/quality_distribution.py, src/evaluation.py, README.md; ortak kod ve rapor kontrolleri.

Rapor bölümleri: Dataset Description, Model Performance Comparison, Discussion and Limitations, Conclusion ve raporun genel bütünleştirilmesi.
1. Exploratory Data Analysis (EDA)
- Red ve white wine datasetlerinin detaylı incelenmesi
- Descriptive statistics oluşturulması
- Feature dağılımlarının incelenmesi
- Histogram ve boxplot grafiklerinin oluşturulması
- Correlation heatmap hazırlanması
- IQR yöntemiyle outlier tespiti
- Feature'lar ile quality arasındaki ilişkilerin incelenmesi
- Elde edilen sonuçların yorumlanması
Sorumlu: Barış Kemal Gür

Dosya: src/eda.py

Rapor bölümü: 6.3. Exploratory Data Analysis (EDA)
2. Feature Selection
- Feature selection yöntemlerinin incelenmesi
- Quality tahmininde önemli olan feature'ların belirlenmesi
- Eğitim verisinde ANOVA F-test ile beş özelliğin seçilmesi
- ANOVA F-skorlarının görselleştirilmesi
- Seçilen feature'ların ve seçim nedenlerinin açıklanması
Sorumlu: İrem Özbilgin

Dosya: src/feature_selection.py

Rapor bölümü: 6.4. Feature Selection
3. Decision Tree
- Decision Tree algoritmasının çalışma mantığının incelenmesi
- Algoritmanın Python ile uygulanması
- Model parametrelerinin araştırılması
- Tüm feature'lar ve seçilmiş feature'lar ile deney yapılması
- Model performansının değerlendirilmesi
- Decision Tree görselleştirmesinin hazırlanması
- Sonuçların yorumlanması
Sorumlu: Akif Eren Erverdi

Dosya: src/decision_tree.py

Rapor bölümü: 6.6. Decision Tree
4. Random Forest
- Random Forest algoritmasının çalışma mantığının incelenmesi
- Algoritmanın Python ile uygulanması
- Model parametrelerinin araştırılması
- Tüm feature'lar ve seçilmiş feature'lar ile deney yapılması
- Model performansının değerlendirilmesi
- Feature importance sonuçlarının görselleştirilmesi
- Sonuçların yorumlanması
Sorumlu: Berkin Yenidede

Dosya: src/random_forest.py

Rapor bölümü: 6.8. Random Forest
5. K-Nearest Neighbors (KNN)
- KNN algoritmasının çalışma mantığının incelenmesi
- Distance metric ve K değerinin araştırılması
- Feature scaling işleminin etkisinin incelenmesi
- Algoritmanın Python ile uygulanması
- Farklı K değerleri ile deney yapılması
- Tüm feature'lar ve seçilmiş feature'lar ile deney yapılması
- Model performansının değerlendirilmesi
- Sonuçların yorumlanması
Sorumlu: Emirhan Dellal

Dosya: src/knn.py

Rapor bölümü: 6.7. K-Nearest Neighbors (KNN)
GitHub İş Akışı
Proje boyunca ekip üyeleri kendi görevlerine ait branch'lerde çalıştı. Kodlar pull request ve kontroller aracılığıyla main branch'ine birleştirildi. Aşağıdaki örnekler kullanılan geliştirme yaklaşımını ve olası sonraki güncellemeleri açıklamaktadır.
Branch	Görev
main	Projenin ortak ve kontrol edilmiş hali
preprocessing	Data Preprocessing
eda	Exploratory Data Analysis
feature-selection	Feature Selection
decision-tree	Decision Tree
random-forest	Random Forest
knn	KNN


Branch Oluşturma
Örneğin EDA görevini üstlenen kişi:
git switch main
git pull origin main
git switch -c eda
Branch adları görev örnekleridir; yeni bir görev için uygun bir branch adı seçilebilir.
Yapılan Değişiklikleri GitHub'a Yükleme
Örneğin EDA üzerinde çalışıyorsanız:
git add src/eda.py results/figures/eda/ results/tables/eda/
git commit -m "Add EDA visualizations"
git push -u origin eda
Çalışmalar hazır olduğunda GitHub üzerinden Pull Request açılır. Kodlar kontrol edildikten sonra main branch ile birleştirilir.
Geliştirme İlkeleri
- Herkes kendi branch'i ve görevine ait dosyalar üzerinden ilerlesin.
- Main branch'e doğrudan push yapmayalım.
- Orijinal dataset dosyalarını değiştirmeyelim.
- Kodlarda anlaşılır değişken isimleri kullanalım.
- Gerekli yerlerde yorum satırları ekleyelim.
- Grafikleri results/figures/ altında ilgili analiz veya algoritma klasörüne kaydedelim.
- Sonuç tablolarını results/tables/ altında ilgili analiz veya algoritma klasörüne ekleyelim.
- Commit mesajlarında ne yaptığımızı belirtelim.
- Model karşılaştırmalarında ortak preprocessing ve evaluation standartlarını kullanalım.
- Feature selection ve scaling işlemlerinde data leakage oluşmamasına dikkat edelim.
- Yaptığımız işlemlerin nedenlerini ve sonuçlarını raporda açıklayalım.
Bu ilkeler deneylerin tutarlılığını ve yeniden üretilebilirliğini desteklemek için kullanıldı.
Model Evaluation
Model performanslarını karşılaştırmak için aşağıdaki metrikler ve değerlendirme araçları kullanıldı:
- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix
Ortak Deney Koşulları
- Red ve white wine datasetleri ayrı değerlendiriliyor.
- Exact duplicate kayıtlar kaldırılıyor.
- Quality değerleri orijinal sınıflarıyla korunuyor.
- Training set: %80
- Test set: %20
- Stratified train-test split
- Random state: 42
- Red wine: 5-fold cross-validation
- White wine: 4-fold cross-validation
- CV: StratifiedKFold, shuffle=True, random_state=42; white wine'ın en nadir eğitim sınıfında dört örnek bulunduğu için dört kat kullanılıyor.
- Feature selection: ANOVA F-test (Top 5)
- Hyperparameter selection: ortalama CV Macro F1-score (GridSearchCV, scoring="f1_macro")
- Feature selection, cross-validation pipeline içerisinde uygulanıyor.
- KNN için feature scaling etkisi ayrıca inceleniyor.
- Outlier kayıtlar analiz ediliyor ancak datasetlerden çıkarılmıyor.
- En iyi pipeline tam eğitim kümesinde yeniden fit ediliyor; test verisi özellik seçimi, ölçekleme veya parametre ayarında kullanılmıyor.
- Macro metriklerde orijinal sınıflar dahil ediliyor ve tanımsız değerler için zero_division=0 kullanılıyor.
Modeller tüm feature'lar ve seçilmiş feature'lar kullanılarak karşılaştırılıyor.
Modele Özgü Ayarlar
Model	Parametre araması	Diğer ayarlar
Decision Tree	criterion: gini/entropy; max_depth: 3, 5, 10, None; min_samples_leaf: 1, 5, 10	Ölçekleme yok; random_state=42; sınıf ağırlığı kullanılmıyor.
KNN	n_neighbors: 1, 3, 5, 7, 9, 11, 15, 19, 25; metric: euclidean/manhattan	All/selected × scaled/unscaled; StandardScaler yalnızca scaled pipeline'larda; komşu ağırlıkları eşit (uniform).
Random Forest	max_depth: None, 12; min_samples_leaf: 1, 2; class_weight: None, balanced	200 ağaç; max_features="sqrt"; random_state=42; ölçekleme yok.


Her yapılandırma ayrı ayarlandığı için performans farkları yalnızca feature selection veya ölçeklemenin etkisini izole etmez; sonuçlar ayarlanmış pipeline'ların karşılaştırmasıdır.
Feature Selection (Rapor 6.4)
python src/feature_selection.py --k 5 komutu, duplicate kayıtlar kaldırıldıktan
sonra modellerle aynı stratified %80/%20 ayrımı ve random_state=42 ile yalnızca
eğitim verisi üzerinde ANOVA F-test skorlarını hesaplar. En yüksek F-skoruna sahip
beş özellik seçilir; p-değeri için ayrıca bir eleme eşiği kullanılmaz. Beş sayısı
ortak deney koşuludur, optimize edilmiş özellik sayısı değildir.
- Red: alcohol, volatile acidity, sulphates, total sulfur dioxide, citric acid.
- White: alcohol, density, volatile acidity, total sulfur dioxide, chlorides.
Kod, results/tables/feature_selection/ altında her veri seti için bir skor tablosu
ve bir seçilen özellik listesi; results/figures/feature_selection/ altında ise
birer ANOVA sıralama grafiği üretir. Bu çıktılar tam eğitim kümesinin özetidir.
Model kodları CSV listelerinden ön seçim yapmaz; ANOVA seçimini her CV eğitim
katında pipeline içinde yeniden öğrenir ve en iyi pipeline'ı tam eğitim
kümesinde yeniden fit eder. Test verisi seçime dahil edilmez.

Pearson korelasyonları EDA'da hesaplanır; ANOVA özellik seçiminin ayrı bir adımı değildir. Güncel feature selection scriptinde mutual information veya yardımcı Random Forest analizi bulunmaz. RF impurity-based feature importance grafikleri, eğitilmiş RF modellerinin yorumlanması için üretilir ve ANOVA seçiminin yerine kullanılmaz.
Güncel Test Sonuçları
Aşağıdaki değerler repository'de kayıtlı deney CSV çıktılarından alınmıştır. Accuracy yüzde, Macro F1 ise 0–1 aralığında verilmiştir. All = 11 özellik; selected = 5 ANOVA özelliği.
Model	Özellikler	Ölçekleme	Red Accuracy	Red Macro F1	White Accuracy	White Macro F1
Decision Tree	All	Yok	50.00%	0.2401	47.79%	0.2495
Decision Tree	Selected	Yok	55.15%	0.2808	48.30%	0.2292
KNN	All	Yok	47.79%	0.2340	43.13%	0.1988
KNN	All	StandardScaler	55.51%	0.3032	47.79%	0.2558
KNN	Selected	Yok	47.06%	0.2351	41.99%	0.1961
KNN	Selected	StandardScaler	56.62%	0.3428	50.19%	0.2250
Random Forest	All	Yok	59.56%	0.2771	55.99%	0.3136
Random Forest	Selected	Yok	59.19%	0.3420	52.71%	0.2722


Macro Precision, Macro Recall, CV skorları ve diğer ayrıntılar için:
- [Decision Tree sonuçları](results/tables/decision_tree/decision_tree_results.csv)
- [KNN sonuçları](results/tables/knn/knn_results.csv) ve [CV parametre sonuçları](results/tables/knn/knn_cv_tuning.csv)
- [Random Forest sonuçları](results/tables/random_forest/random_forest_aligned/random_forest_metrics.csv), [CV ve sınıf bazlı çıktılar](results/tables/random_forest/random_forest_aligned/) ve [çalıştırma kaydı](results/tables/random_forest/random_forest_aligned/random_forest_run.json)
- [EDA tabloları](results/tables/eda/) ve [ANOVA tabloları](results/tables/feature_selection/)
Her analizin PNG grafikleri results/figures/ altında aynı adlı klasörde bulunur. RF için alt klasör random_forest/random_forest_aligned/ şeklindedir.

Bu test ayrımında en yüksek gözlenen Macro F1, red wine için selected/scaled KNN'de (0.3428), white wine için all-feature RF'de (0.3136) elde edildi. En yüksek Accuracy her iki veri setinde de all-feature RF'ye ait. Red wine'daki KNN ve RF'nin en yüksek Macro F1 değerleri arasındaki küçük fark istatistiksel üstünlük kanıtı olarak yorumlanmamalıdır. Nadir sınıfların test örnek sayıları az olduğundan accuracy ile macro metrikler birlikte değerlendirilmelidir.
Karşılaştırma Grafikleri
Test Accuracy:
 
Test Macro F1-score:
 
Bulgular ve Sınırlılıklar
- Red wine için en yüksek test Accuracy: all-feature Random Forest (%59.56). En yüksek test Macro F1: selected/scaled KNN (0.3428); selected Random Forest (0.3420) ile arasındaki fark çok küçüktür.
- White wine için en yüksek test Accuracy (%55.99) ve Macro F1 (0.3136): all-feature Random Forest.
- Ortalama CV Macro F1 açısından red wine için all/scaled KNN (0.3363), white wine için all-feature Random Forest (0.2926) en yüksek skoru aldı. Model seçimi test sonuçlarına değil, eğitim ve CV sonuçlarına dayanmalıdır.
- Beş özellikli konfigürasyonlar red wine'da ilgili tüm karşılaştırmalarda test Macro F1'i artırırken white wine'da düşürdü. KNN'de ölçekleme, dört karşılaştırmanın tamamında test Macro F1'i artırdı. Hiperparametreler ayrı ayrı ayarlandığından bu farklar tek başına preprocessing adımının nedensel etkisini göstermez.
- Sınırlılıklar: sınıf dengesizliği, tek train–test ayrımı, nadir sınıflarda düşük örnek sayısı, ordinal hedefin standart multiclass sınıflandırma olarak ele alınması, sabit beş özellik seçimi ve veri setinin belirli bir şarap türü/bölgesiyle sınırlı olması.
Proje Durumu
Proje deneyleri, sunumu ve rapor hazırlığı tamamlandı. Sunum 8 Aralık 2026 tarihinde yapıldı; karşılaştırma görselleri ve son rapor düzenlemeleri 14 Aralık 2026 tarihinde tamamlandı. Teslim ve repository erişim kontrolü ayrı idari adımlardır.
Tamamlananlar
- [x] Project Topic Selection
- [x] Introduction
- [x] Problem Statement
- [x] Project Objectives
- [x] Literature Review
- [x] Dataset Description
- [x] Tools & Technologies
- [x] GitHub Repository Setup
- [x] Python Environment Setup
- [x] Initial Dataset Analysis
- [x] Quality Distribution Graphs
- [x] Research Design and Workflow
- [x] Data Preprocessing
- [x] Exploratory Data Analysis
- [x] Outlier Detection
- [x] Feature Selection
- [x] Decision Tree Implementation
- [x] Random Forest Implementation
- [x] KNN Implementation
- [x] Model Evaluation
- [x] Feature Selection Performance Comparison
- [x] Comparative Model Evaluation Visualizations
- [x] Comparison with Previous Studies
- [x] Results and Discussion
- [x] Final Report
- [x] Final Presentation
Ekip Üyeleri
- Ayşe Su USLU – Project Leader
- Barış Kemal GÜR
- Emirhan DELLAL
- Akif Eren ERVERDİ
- Berkin YENİDEDE
- İrem ÖZBİLGİN
Kaynak
Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009).
Wine Quality. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems, 47(4), 547–553. https://doi.org/10.1016/j.dss.2009.05.016

Diğer akademik çalışmaların künyeleri ve ayrıntılı literatür karşılaştırması proje raporunun References ve Literature Review bölümlerinde yer almaktadır.
