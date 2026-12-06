# Wine Quality Prediction

Maltepe Üniversitesi – Software Engineering  
Data Mining Course – Final Project

## Proje Hakkında

Bu projede şarapların fizikokimyasal özelliklerinden yola çıkarak kalite tahmini yapmayı amaçlıyoruz. UCI Wine Quality Dataset üzerinden veri analizi yapıp üç farklı Machine Learning algoritmasını uygulayacağız:

- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)

Bu algoritmaların performanslarını karşılaştıracağız. Ayrıca feature selection uygulayarak tüm özelliklerin kullanıldığı modeller ile seçilmiş özelliklerin kullanıldığı modeller arasındaki performans farkını inceleyeceğiz.

Projenin sonunda kendi sonuçlarımızı Literature Review kısmında araştırdığımız akademik çalışmalarla karşılaştıracağız.

## Dataset

UCI Wine Quality Dataset:
https://archive.ics.uci.edu/dataset/186/wine+quality

| Dataset | Kayıt Sayısı | Feature Sayısı |
|---|---:|---:|
| Red Wine | 1599 | 11 |
| White Wine | 4898 | 11 |
| Toplam | 6497 | 11 |

Her iki dataset içerisinde 11 input feature ve `quality` isimli bir target variable bulunuyor.

Dataset dosyaları `data/` klasörüne eklendi. İlk veri incelemesi ve quality distribution grafikleri hazırlandı.

Orijinal dataset dosyalarını değiştirmeden ilerleyelim.

## Kullanacağımız Araçlar

- Python
- Visual Studio Code
- Git & GitHub
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn

Raporu Microsoft Word üzerinden, kodları ise bu GitHub repository üzerinden ortak şekilde hazırlayacağız.

## Proje Klasör Yapısı

Aşağıdaki yapı proje ilerledikçe tamamlanacak.

wine-quality-prediction/
├── data/
│   ├── winequality-red.csv
│   ├── winequality-white.csv
│   └── winequality.names
├── src/
│   ├── dataset_overview.py
│   ├── quality_distribution.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── feature_selection.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   ├── knn.py
│   └── evaluation.py
├──results/
│   ├── figures/
│   │   ├── decision_tree/
│   │   ├── eda/
│   │   ├── knn/
│   │   ├── quality_distribution/
│   │   └── random_forest/
│   │       └── random_forest_aligned/
│   └── tables/
│       ├── decision_tree/
│       ├── eda/
│       ├── knn/
│       └── random_forest/
│           └── random_forest_aligned/
├── requirements.txt
├── .gitignore
└── README.md


- `data/`: Dataset dosyaları
- `src/`: Python kodları
- `results/figures/`: Oluşturduğumuz grafikler
- `results/tables/`: Analiz ve karşılaştırma tabloları
- `requirements.txt`: Kullanılan Python kütüphaneleri ve sürümleri

## Kurulum

Herkes ayrı bir proje açmak yerine bu repository'yi kendi bilgisayarına clone ederek çalışacak.

### 1. Repository'yi Clone Etme

GitHub davetini kabul ettikten sonra terminalde:


git clone https://github.com/suuslu/wine-quality-prediction.git
cd wine-quality-prediction


Ardından proje klasörünü VS Code üzerinden açabilirsiniz.

### 2. Virtual Environment Oluşturma

Herkes kendi bilgisayarında virtual environment oluşturmalı.

macOS / Linux (varsa aynı zaten):


python3 -m venv .venv
source .venv/bin/activate


Windows (PowerShell):


python -m venv .venv
.venv\Scripts\Activate.ps1


### 3. Kütüphaneleri Yükleme

Gerekli kütüphanelerin listesi requirements.txt dosyasında hazır.


python -m pip install -r requirements.txt


### 4. Kurulumu Kontrol Etme


python src/dataset_overview.py


Aşağıdaki çıktıları alıyorsanız dataset doğru şekilde okunuyor demektir:


Red Wine Dataset: (1599, 12)
White Wine Dataset: (4898, 12)


## İş Bölümü

### Project Management & Data Preprocessing

- Proje ortamının hazırlanması
- Dataset'in ilk incelemesinin yapılması
- Data preprocessing işlemlerinin hazırlanması
- Ortak deney koşullarının belirlenmesi
- Model sonuçlarının karşılaştırılması
- Kodların ve raporun birleştirilmesi

Sorumlu: Ayşe Su Uslu

Dosyalar: `preprocessing.py`, `evaluation.py`

### 1. Exploratory Data Analysis (EDA)

- Red ve white wine datasetlerinin detaylı incelenmesi
- Descriptive statistics oluşturulması
- Feature dağılımlarının incelenmesi
- Histogram ve boxplot grafiklerinin oluşturulması
- Correlation heatmap hazırlanması
- IQR yöntemiyle outlier tespiti
- Feature'lar ile quality arasındaki ilişkilerin incelenmesi
- Elde edilen sonuçların yorumlanması

Dosya: `eda.py`

Rapor bölümü: 6.3. Exploratory Data Analysis (EDA)

### 2. Feature Selection

- Feature selection yöntemlerinin incelenmesi
- Quality tahmininde önemli olan feature'ların belirlenmesi
- Belirlenen feature selection yönteminin uygulanması
- Feature importance sonuçlarının görselleştirilmesi
- Seçilen feature'ların ve seçim nedenlerinin açıklanması

Dosya: `feature_selection.py`

Rapor bölümü: 6.4. Feature Selection

### 3. Decision Tree

- Decision Tree algoritmasının çalışma mantığının incelenmesi
- Algoritmanın Python ile uygulanması
- Model parametrelerinin araştırılması
- Tüm feature'lar ve seçilmiş feature'lar ile deney yapılması
- Model performansının değerlendirilmesi
- Decision Tree görselleştirmesinin hazırlanması
- Sonuçların yorumlanması

Dosya: `decision_tree.py`

Rapor bölümü: 6.6. Decision Tree

### 4. Random Forest

- Random Forest algoritmasının çalışma mantığının incelenmesi
- Algoritmanın Python ile uygulanması
- Model parametrelerinin araştırılması
- Tüm feature'lar ve seçilmiş feature'lar ile deney yapılması
- Model performansının değerlendirilmesi
- Feature importance sonuçlarının görselleştirilmesi
- Sonuçların yorumlanması

Dosya: `random_forest.py`

Rapor bölümü: 6.8. Random Forest

### 5. K-Nearest Neighbors (KNN)

- KNN algoritmasının çalışma mantığının incelenmesi
- Distance metric ve K değerinin araştırılması
- Feature scaling işleminin etkisinin incelenmesi
- Algoritmanın Python ile uygulanması
- Farklı K değerleri ile deney yapılması
- Tüm feature'lar ve seçilmiş feature'lar ile deney yapılması
- Model performansının değerlendirilmesi
- Sonuçların yorumlanması

Dosya: `knn.py`

Rapor bölümü: 6.7. K-Nearest Neighbors (KNN)

## GitHub Üzerinden Nasıl Çalışacağız?

Herkes kendi görevine ait branch üzerinde çalışacak. Böylece kodlarımız birbirine karışmadan aynı proje içerisinde ilerleyebileceğiz.

| Branch | Görev |
| main | Projenin ortak ve kontrol edilmiş hali |
| preprocessing | Data Preprocessing |
| eda | Exploratory Data Analysis |
| feature-selection | Feature Selection |
| decision-tree | Decision Tree |
| random-forest | Random Forest |
| knn | KNN |

### Branch Oluşturma

Örneğin EDA görevini üstlenen kişi:


git switch main
git pull origin main
git switch -c eda


Herkes kendi görevine göre branch ismini değiştirebilir, siz bilirsiniz.

### Yapılan Değişiklikleri GitHub'a Yükleme

Örneğin EDA üzerinde çalışıyorsanız:


git add .
git commit -m "Add EDA visualizations"
git push -u origin eda


!!!!!Çalışmalar hazır olduğunda GitHub üzerinden Pull Request açalım. Kodları kontrol ettikten sonra main branch ile birleştireceğiz.!!!!!!

## Çalışırken Dikkat Edelim

- Herkes kendi branch'i ve görevine ait dosyalar üzerinden ilerlesin.
- Main branch'e doğrudan push yapmayalım.
- Orijinal dataset dosyalarını değiştirmeyelim.
- Kodlarda anlaşılır değişken isimleri kullanalım.
- Gerekli yerlerde yorum satırları ekleyelim.
- Grafikleri `results/figures/` altında ilgili analiz veya algoritma klasörüne kaydedelim.
- Sonuç tablolarını `results/tables/` altında ilgili analiz veya algoritma klasörüne ekleyelim.
- Commit mesajlarında ne yaptığımızı belirtelim.
- Model karşılaştırmalarında ortak preprocessing ve evaluation standartlarını kullanalım.
- Feature selection ve scaling işlemlerinde data leakage oluşmamasına dikkat edelim.
- Yaptığımız işlemlerin nedenlerini ve sonuçlarını raporda açıklayalım.

Sadece çalışan bir kod elde etmek yerine, kullandığımız yöntemlerin mantığını ve sonuçlarını da anlayarak ilerleyelim.

## Model Evaluation

Model performanslarını karşılaştırmak için aşağıdaki metrikleri kullanıyoruz:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix

### Ortak Deney Koşulları

- Red ve white wine datasetleri ayrı değerlendiriliyor.
- Exact duplicate kayıtlar kaldırılıyor.
- Quality değerleri orijinal sınıflarıyla korunuyor.
- Training set: %80
- Test set: %20
- Stratified train-test split
- Random state: 42
- Red wine: 5-fold cross-validation
- White wine: 4-fold cross-validation
- Feature selection: ANOVA F-test (Top 5)
- Hyperparameter selection: Macro F1-score
- Feature selection, cross-validation pipeline içerisinde uygulanıyor.
- KNN için feature scaling etkisi ayrıca inceleniyor.
- Outlier kayıtlar analiz ediliyor ancak datasetlerden çıkarılmıyor.

Modeller tüm feature'lar ve seçilmiş feature'lar kullanılarak karşılaştırılıyor.

### Feature Selection (Rapor 6.4)

`python src/feature_selection.py --k 5` komutu, duplicate kayıtlar kaldırıldıktan
sonra modellerle aynı stratified %80/%20 ayrımı ve `random_state=42` ile yalnızca
eğitim verisi üzerinde ANOVA F-test skorlarını hesaplar. En yüksek F-skoruna sahip
beş özellik seçilir; p-değeri için ayrıca bir eleme eşiği kullanılmaz. Beş sayısı
ortak deney koşuludur, optimize edilmiş özellik sayısı değildir.

- Red: alcohol, volatile acidity, sulphates, total sulfur dioxide, citric acid.
- White: alcohol, density, volatile acidity, total sulfur dioxide, chlorides.

Kod, `results/tables/feature_selection/` altında her veri seti için bir skor tablosu
ve bir seçilen özellik listesi; `results/figures/feature_selection/` altında ise
birer ANOVA sıralama grafiği üretir. Bu çıktılar tam eğitim kümesinin özetidir.
Model kodları CSV listelerinden ön seçim yapmaz; ANOVA seçimini her CV eğitim
katında pipeline içinde yeniden öğrenir ve en iyi pipeline'ı tam eğitim
kümesinde yeniden fit eder. Test verisi seçime dahil edilmez.

6.4 bölümü yaklaşık 1–2 sayfada yöntem ve gerekçeyi, eğitim verisiyle seçim
prosedürünü, seçilen özellikleri ve kısa bir sınırlılık açıklamasını kapsar.
Pearson korelasyonları EDA'da, modelin feature importance değerleri Random Forest
bölümünde; Accuracy/Macro F1 karşılaştırmaları ve literatürle performans
karşılaştırması ise model sonuçlarından sonraki sonuçlar/tartışma bölümünde ele alınır.

## Proje Durumu

### Tamamlananlar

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
- [ ] Research Design and Workflow
- [ ] Data Preprocessing
- [ ] Exploratory Data Analysis
- [ ] Outlier Detection
- [ ] Feature Selection
- [ ] Decision Tree Implementation
- [ ] Random Forest Implementation
- [ ] KNN Implementation
- [ ] Model Evaluation
- [ ] Feature Selection Performance Comparison
- [ ] Comparison with Previous Studies
- [ ] Results and Discussion
- [ ] Final Report
- [ ] Final Presentation

## Ekip Üyeleri

- Ayşe Su USLU – Project Leader
- Barış Kemal GÜR
- Emirhan DELLAL
- Akif Eren ERVERDİ
- Berkin YENİDEDE
- İrem ÖZBİLGİN

## Kaynak

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009).
Wine Quality. UCI Machine Learning Repository.
