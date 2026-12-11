# Banka, telefonla pazarlama kampanyasında müşterileri arayıp vadeli mevduat
# açmaya ikna etmeye çalışıyor. Ama aramaların çoğu boşa gidiyor (~%89 "hayır") —
# her arama zaman ve maliyet.
#
# İş problemi: Bir müşterinin vadeli mevduat açma olasılığını önceden tahmin edip,
# bankanın doğru kişileri aramasını sağlamak. Böylece aynı bütçeyle daha çok mevduat, daha az boşa arama.



# age — Müşterinin yaşı (sayısal).
# job — Meslek türü (admin, blue-collar, retired, student vb.).
# admin. — İdari / ofis işleri
# blue-collar — Mavi yaka, bedensel/işçi işleri
# entrepreneur — Girişimci / kendi işini kuran
# housemaid — Ev hizmetlisi
# management — Yönetici
# retired — Emekli
# self-employed — Serbest meslek (kendi hesabına çalışan)
# services — Hizmet sektörü (garson, kasiyer vb.)
# student — Öğrenci
# technician — Teknisyen / teknik eleman
# unemployed — İşsiz
# unknown — Bilinmiyor (eksik veri)

# marital — Medeni durum (evli, bekar, boşanmış/dul).
# education — Eğitim seviyesi (ilkokul, lise, üniversite vb.).
# default — Kredi borcunda temerrüt var mı (no/yes/unknown).
# housing — Konut kredisi var mı (no/yes/unknown).
# loan — Bireysel kredi var mı (no/yes/unknown).
# contact — İletişim türü (cep telefonu / sabit hat).
# month — Son aramanın yapıldığı ay.
# day_of_week — Son aramanın yapıldığı gün (pzt–cum).
# duration — Son aramanın saniye cinsinden süresi — leakage, modele koyma (arama bitmeden bilinmez).
# campaign — Bu kampanyada bu müşteriye yapılan arama sayısı.
# pdays — Önceki kampanyadan bu yana geçen gün (999 = hiç aranmadı).
# previous — Bu kampanyadan önce yapılan arama sayısı.
# poutcome — Önceki kampanyanın sonucu (başarı/başarısız/yok).
# emp.var.rate (istihdam değişim oranı) — İstihdamın çeyrekten çeyreğe ne yönde/ne kadar değiştiğini
# gösteren gösterge; negatifse işsizlik artıyor, ekonomi daralıyor demektir.

# cons.price.idx (tüketici fiyat endeksi) — Mal ve hizmet fiyatlarının genel seviyesi, yani enflasyon göstergesi;
# yükseldikçe hayat pahalılığı artar.

# cons.conf.idx (tüketici güven endeksi) — İnsanların ekonomiye ve kendi mali durumlarına duyduğu güven;
# düşükse harcama/yatırım iştahı az demektir.

# euribor3m (3 aylık Euribor) — Avrupa bankalararası 3 aylık faiz oranı; genel faiz ortamını yansıtır,
# mevduat getirisini doğrudan etkiler.

# nr.employed (çalışan sayısı) — Ülkedeki toplam istihdam edilen kişi sayısı (çeyreklik); genel ekonomik
# aktivitenin büyüklük göstergesi.

# # y — Hedef: müşteri vadeli mevduat açtı mı (yes/no).




import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from narwhals import dataframe
from sklearn.preprocessing import LabelEncoder

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 1000)

data = pd.read_csv('bank-additional-full.csv', sep=";")
data.head()

data.info()
data.isnull().sum()
# eksık verımız yok

# genel resme bakalım

def check_df(dataframe, head=5):
    """Veri setine hızlı genel bakış: shape, tipler, head/tail, eksik değer, çeyreklikler."""
    print("##################### Shape #####################")
    print(dataframe.shape)
    print("##################### Types #####################")
    print(dataframe.dtypes)
    print("##################### Head #####################")
    print(dataframe.head(head))
    print("##################### Tail #####################")
    print(dataframe.tail(head))
    print("##################### NA #####################")
    print(dataframe.isnull().sum())
    print("##################### Quantiles #####################")
    print(dataframe.describe([0, 0.05, 0.50, 0.95, 0.99, 1]).T)

check_df(data)

# Yorumlar
# Age: ortalama 40 medyan 38 verımızde genel %95 ı 58 yasın altında bıorkac uc degerımız var

# duration - mean 258 medyan 180 degısken saga carpık
# arama süresi ama kimi arayacağına aramadan önce karar verirsin, süre ise ancak arama
# bittikten sonra belli olur  yani tahmin anında elinde olmayan bir bilgiyle tahmin yapmış
# olursun, o yüzden leakage.

# campaign: msuterılerın cogu 1-2 kez aranmıs %99 dan sonra uc degerler var sga carpık
# pdays: 999 hıc arnamayandaı ve degerlerımız 999 tarafında yogun msuterılerın cogu aranmamıs
# previous: ortalama 0.17 medyan 0 p days baglanıtlı musterılerın cogu kampnaya ocne temas olmamıs


# degıskenlerı yakalayalaım (cat, num, car)

def grab_col_names(dataframe, cat_th=10, car_th=20):
    cat_cols = [col for col in dataframe.columns if dataframe[col].dtypes == "str"]
    num_but_cat = [col for col in dataframe.columns
                   if dataframe[col].nunique() < cat_th and dataframe[col].dtypes != "str"]

    cat_but_car = [col for col in dataframe.columns
                   if dataframe[col].nunique() > car_th and dataframe[col].dtypes == "str"]

    cat_cols = cat_cols + num_but_cat
    cat_cols = [col for col in cat_cols if col not in cat_but_car]

    num_cols = [col for col in dataframe.columns if dataframe[col].dtypes != "str"]
    num_cols = [col for col in num_cols if col not in num_but_cat]

    print(f"Observations: {dataframe.shape[0]}")
    print(f"Variables: {dataframe.shape[1]}")
    print(f'cat_cols: {len(cat_cols)}')
    print(f'num_cols: {len(num_cols)}')
    print(f'cat_but_car: {len(cat_but_car)}')
    print(f'num_but_cat: {len(num_but_cat)}')
    return cat_cols, num_cols, cat_but_car

data.head()
cat_cols, num_cols, cat_but_car = grab_col_names(data)

cat_cols # 12 adet kategorık
# ['job',
#  'marital',
#  'education',
#  'default',
#  'housing',
#  'loan',
#  'contact',
#  'month',
#  'day_of_week',
#  'poutcome',
#  'y',
#  'previous']
num_cols # 9  adet sayısal
# ['age',
#  'duration',
#  'campaign',
#  'pdays',
#  'emp.var.rate',
#  'cons.price.idx',
#  'cons.conf.idx',
#  'euribor3m',
#  'nr.employed']


# kategorık degıskne analızı
import seaborn as sns
import matplotlib.pyplot as plt
def cat_summary(dataframe, col_name, plot=False):
    print(pd.DataFrame({col_name: dataframe[col_name].value_counts(),
                        "Ratio": 100 * dataframe[col_name].value_counts() / len(dataframe)}))
    print("##########################################")
    if plot:
        sns.countplot(x=dataframe[col_name], data=dataframe)
        plt.show(block=True)

# her kateogrık degıskene sırasyıla bakalım
for col in cat_cols:
    cat_summary(data, col, plot=True)

# job            admin blue-collar technician baskın, student housemaid az, unknown çok az
# marital        married yarıdan fazla, single ikinci, unknown yok denecek kadar
# education      university ve high school başı çekiyor, illiterate neredeyse yok nadir sınıf
# default        no baskın unknown ikinci ama yes neredeyse sıfır bilgi değeri düşük
# housing        yes no dengeli unknown az sorunsuz
# loan           no baskın yes azınlık unknown az
# contact        cellular telephone dan fazla
# month          may çok yüksek aralık eylül aralık çok düşük mevsimsellik var
# day_of_week    günler neredeyse eşit zayıf değişken olabilir
# poutcome       nonexistent baskın çünkü çoğu önce aranmamış success çok az
# y              no yaklaşık 36500 yes yaklaşık 4600 yani yüzde 11 dengesiz

# sayısal degısken analızı

def num_summary(dataframe, numerical_col, plot=False):
    quantiles = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
    print(dataframe[numerical_col].describe(quantiles).T)
    if plot:
        dataframe[numerical_col].hist(bins=20)
        plt.xlabel(numerical_col)
        plt.ylabel(numerical_col)
        plt.show(block=True)


for col in num_cols:
    num_summary(data, col, plot=True)

# Yorumlar
# age             sağa çarpık 30-40 yoğun 60 sonrası ince kuyruk
# duration        aşırı sağa çarpık çoğu 0-500 uzun kuyruk zaten düşecek
# campaign        aşırı sağa çarpık çoğu 1-3 arama 10 üstü outlier
# pdays           999 bloğu neredeyse her şey küçük bir grup 0-30 gizli bayrak
# emp.var.rate    sürekli değil basamaklı birkaç dönem değeri makro gösterge
# cons.price.idx  birkaç ayrık değerde yığılma döneme bağlı sürekli değil
# cons.conf.idx   basamaklı birkaç tepe hepsi negatif döneme bağlı
# euribor3m       çift tepeli ya 1 civarı ya 5 civarı ara neredeyse boş
# nr.employed     basamaklı birkaç değer yüksek istihdam dönemlerinde yığılma


# degıskenlerın bagımlı/targt ıle ılıskısı analızı

def target_summary_with_cat(dataframe, target, categorical_col):
    print(categorical_col)
    print(pd.DataFrame({"TARGET_MEAN": dataframe.groupby(categorical_col)[target].mean(),
                        "Count": dataframe[categorical_col].value_counts(),
                        "Ratio": 100 * dataframe[categorical_col].value_counts() / len(dataframe)}),
          end="\n\n\n")

# y yı yes/nıo degıl 1/0 yapmak gerek hata almamak adına cunku .mean() alınacak
data["y"] = data["y"].map({"yes": 1, "no": 0})
data.head()

for col in cat_cols:
    target_summary_with_cat(data, "y", col)

# Yorumlar
# job        student 31 retired 25 taban üstü güçlü, blue-collar 7 services 8 düşük
#            emekli ve öğrenci küçük havuz ama yüksek dönüş, hedefli aramaya değer
#            mavi yaka kalabalık ama düşük dönüş, kitlesel arama verimsiz
#
# education  üniversite 13.7 taban üstü, basic.6y basic.9y 8 düşük
#            eğitim arttıkça dönüş artıyor, eğitimli kitle daha açık
#            illiterate 22 ama 18 kişi, güvenilmez yok say
#
# contact    cellular 14.7 telephone 5.2 en net ayrımlardan biri
#            cepten arama sabit hattın 3 katı, sabit hat bütçe israfı sinyali
#
# month      mar 50 dec 49 sep 45 oct 44 çok yüksek, may 6.4 en düşük ama en kalabalık
#            düşük hacimli aylar yüksek dönüş muhtemelen seçili hedefli kampanya
#            mayıs kitlesel ve verimsiz, buradaki bütçe sorgulanmalı
#            uyarı ay ekonomik değişkenlerle iç içe, tek başına neden deme
#
# poutcome   success 65 failure 14 nonexistent 8.8 en güçlü değişken
#            önceki kampanyada evet demiş kişi neredeyse kesin tekrar açıyor altın segment
#            hiç temas olmamış çoğunluk taban altı
#
# previous   0 da 8.8 arttıkça yükseliyor 2 de 46 3 te 59 güçlü monoton
#            daha önce temas kurulmuş kişi çok daha sıcak, tekrar temas değerli
#            uyarı yüksek previous larda n küçük 5 6 7 güvenilmez
#
# default    no 12.9 unknown 5.2 yes 0 ama n 3
#            yes pratikte yok değişken zayıf, unknown düşük dönüş yani bilmeme kötü sinyal

def target_summary_with_num(dataframe, target, numerical_col):
    print(dataframe.groupby(target).agg({numerical_col: "mean"}), end="\n\n\n")


for col in num_cols:
    target_summary_with_num(data, "y", col)


# Yorumlar

# age           39.9 vs 40.9 neredeyse aynı, lineer olarak zayıf
#               ama dikkat öğrenci genç ve emekli yaşlı ikisi de yüksek dönüşlüydü
#               ortalama bunu gizler yani yaş etkisi doğrusal değil uçlarda
# duration      221 vs 553 çok büyük fark ama leakage, modelde yok yorum boş
# campaign      2.63 vs 2.05 açanlar daha az aranmış, çok arama dönüşü düşürüyor hafif sinyal
# pdays         984 vs 792 açanlar daha yakın zamanda aranmış ama 999 baskın olduğu için
#               bu fark aslında küçük önce aranmış gruptan geliyor
# emp.var.rate  0.25 vs -1.23 büyük fark açanlar ekonomi daralırken yoğun güçlü sinyal
# cons.price.idx 93.6 vs 93.35 küçük fark zayıf
# cons.conf.idx -40.6 vs -39.8 küçük fark zayıf
# euribor3m     3.81 vs 2.12 büyük fark açanlar düşük faiz dönemlerinde güçlü sinyal
# nr.employed   5176 vs 5095 açanlar düşük istihdam dönemlerinde orta güçlü sinyal


# korelasyon
num_cols
data[num_cols].corr()
# grafık ısı harıtası

f, ax = plt.subplots(figsize=(15, 10))
sns.heatmap(data[num_cols].corr(), annot=True, fmt=".2f", ax=ax, cmap="magma")
ax.set_title("Correlation Heatmap", fontsize=20)
plt.show(block=True)

# makro uclu birbirine cok yuksek bagli neredeyse ayni degisken
# emp.var.rate - euribor3m 0.97
# euribor3m - nr.employed 0.95
# emp.var.rate - nr.employed 0.91
# cons.price.idx bu ucluyle orta yuksek bagli 0.52 - 0.78
# cons.conf.idx dusuk bagli nispeten bagimsiz
# pdays makrolarla 0.27 - 0.37 zayif orta iliski
# age campaign duration her seyden bagimsiz

# NOT yuksek korelasyon kesin ayni bilgi demek degil
# korelasyon sadece dogrusal iliskiyi olcer nonlineer katki olabilir
# kavramsal farkli seyler bu donemde birlikte hareket ediyor baska donemde ayrisabilir
# agac tabanli model korelasyona dayanikli uclu tutulabilir
# logistic lineer kurulacaksa multicollinearity riski birini sec ya da indirge
# yani karar modele bagli korlemesine dusme


# aykırı deger - baskılama ıslemını hedef degıskende yapma

def outlier_thresholds(dataframe, col_name, q1=0.05, q3=0.95):
    quartile1 = dataframe[col_name].quantile(q1)
    quartile3 = dataframe[col_name].quantile(q3)

    interquartile_range = quartile3 - quartile1
    up_limit = quartile3 + 1.5 * interquartile_range
    low_limit = quartile1 - 1.5 * interquartile_range

    return low_limit, up_limit

def check_outlier(dataframe, col_name, q1=0.05, q3=0.95):
    low_limit, up_limit = outlier_thresholds(dataframe, col_name, q1, q3)
    return dataframe[(dataframe[col_name] > up_limit) | (dataframe[col_name] < low_limit)].any(axis=None)



def replace_with_threshold(dataframe, variable, q1=0.05, q3=0.95):
    low_limit, up_limit = outlier_thresholds(dataframe, variable, q1, q3)

    dataframe.loc[dataframe[variable] < low_limit, variable] = low_limit
    dataframe.loc[dataframe[variable] > up_limit, variable] = up_limit


# boxplot ıle on ozleme   (0.25 ve 0.75 uzerınden osterme)
for col in num_cols:
    plt.figure(figsize=[6,4])
    sns.boxplot(x=data[col])
    plt.title(col)
    plt.show(block=True)

for col in num_cols:
    low, up = outlier_thresholds(data, col, 0.05, 0.95)
    plt.figure(figsize=(6, 4))
    sns.histplot(data[col], kde=True)
    plt.axvline(low, color="red", linestyle="--")
    plt.axvline(up,  color="red", linestyle="--")
    plt.title(f"{col}  (low={low:.0f}, up={up:.0f})")
    plt.show(block=True)

# campaign    baskıla, üst sınır 16 üstünü 16 ya çek
# age         baskılama aykırı yok ve domain değerli dokunma
# pdays       baskılama yok eşik bozuk 999=999, bu binary isi
# duration    baskılama yok zaten düşecek
# ekonomik 5  baskılama yok aykırı yok


check_outlier(data, "campaign") # true aykırı var
replace_with_threshold(data, "campaign")
check_outlier(data, "campaign") # false aykırı temızlendı


# eksık deger
data.isnull().sum()
for col in cat_cols:
    print(col, (data[col] == "unknown").sum())


# EKSIK DEGER KARARI
# teknik NaN yok, eksikler kategoriklerde unknown olarak gizli
# unknown sayilari default 8597 %21, education 1731 %4.2, housing loan 990, job 330, marital 80
# karar hepsini ayri kategori olarak birak, silme doldurma
# gerekce1 default %21 impute sutunun beste birini uydurur
# gerekce2 unknown rastgele degil sinyal tasiyor default unknown dusuk donus, silmek yanli yapar
# gerekce3 kategorikte missing i ayri seviye tutmak gecerli bir yontem impute sart degil
# not housing ve loan ikisi de 990 muhtemelen ayni satirlar ortak eksik grup
# sayisal tarafta gercek NaN yok, tek gizli eksik pdays 999 bunu encoding sonrasi binary cevirecegiz

data["was_contacted_before"] = (data["pdays"] != 999).astype(int)

from sklearn.preprocessing import LabelEncoder
# encodıınggg
def label_encoder(dataframe, binary_col):
    label_encoder = LabelEncoder()
    dataframe[binary_col] = label_encoder.fit_transform(dataframe[binary_col])
    return dataframe

def one_hot_encoder(dataframe, categorical_cols, drop_first=True):
    dataframe = pd.get_dummies(dataframe, columns=categorical_cols, drop_first=drop_first)
    return dataframe

# binary (2 sınıf) label encode
binary_cols = [col for col in cat_cols if data[col].nunique() == 2 and col != "y"]
# bu sadece contact gelir
for col in binary_cols:
    label_encoder(data, col)

# cok sınıf one hot
ohe_cols = [col for col in cat_cols if col not in binary_cols + ["y", "previous"]]
data = one_hot_encoder(data, ohe_cols, drop_first=True)
data.head()

import warnings
warnings.filterwarnings("ignore")
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


# base model (modeller crossvalidate ıle olacak)
from sklearn.model_selection import cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
X = data.drop(["y", "duration"], axis=1)
y = data["y"]

models = [
    ("LR", LogisticRegression(max_iter=1000)),
    ("CART", DecisionTreeClassifier(random_state=17)),
    ("RF", RandomForestClassifier(random_state=17)),
    ("LGBM", LGBMClassifier(random_state=17))
]

scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

for name, model in models:
    cv_results = cross_validate(model, X, y, cv=5, scoring=scoring)
    print(name)
    for m in scoring:
        print(f"{m}: {cv_results['test_' + m].mean().round(4)}")

# model sonucları
# LR
# accuracy: 0.8134
# precision: 0.2594
# recall: 0.1582
# f1: 0.0879
# roc_auc: 0.3965

# CART
# accuracy: 0.2982
# precision: 0.0248
# recall: 0.2106
# f1: 0.0443
# roc_auc: 0.2597

# RF
# accuracy: 0.3932
# precision: 0.024
# recall: 0.2032
# f1: 0.0429
# roc_auc: 0.081

# LGBM
# accuracy: 0.3842
# precision: 0.0235
# recall: 0.2011
# f1: 0.0421
# roc_auc: 0.2285

# NEDEN BOZUK CIKTI
# veri tarihe gore sirali may 2008 den kasim 2010 a kronolojik
# cross_validate classifier da default StratifiedKFold shuffle=False kullanir
# yani veriyi karistirmadan ardisik 5 parcaya boler her parca farkli bir donem
# ekonomik degiskenler euribor emp.var.rate nr.employed month zamanla degisiyor
# bu yuzden her fold farkli ekonomik kosullara denk geliyor
# model bir donemde ogreniyor hic gormedigi baska donemde test ediliyor
# ornek train de euribor hep 5 civari no demeyi ogreniyor test te euribor 1 cikiyor tahmin tutmuyor
# iliski donemler arasi tersine donunce roc_auc 0.5 altina dusuyor yani sistematik ters tahmin
# accuracy nin cogunluk tabani 0.89 un cok altina inmesi de bu rejim kaymasindan

# COZUM
# StratifiedKFold(n_splits=5, shuffle=True, random_state=17)
# shuffle butun donemleri her folda karistirir
# boylece train ve test ikisi de tum ekonomik kosullari gorur model genellesir
# sonrasinda trees ~0.90 accuracy auc 0.75 0.80 civari normal sonuc gelir

# DERS sirali veride CV yi karistirmadan calistirmak tuzaktir shuffle=True sart

from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=17)



for name, model in models:
    cv_results = cross_validate(model, X, y, cv=skf, scoring=scoring)
    print(name)
    for m in scoring:
        print(f"{m}: {cv_results['test_' + m].mean().round(4)}")

# model sonucları skf karıstırılmıs halı
# LR
# accuracy: 0.9
# precision: 0.6745
# recall: 0.2205
# f1: 0.3316
# roc_auc: 0.7897

# CART
# accuracy: 0.8402
# precision: 0.3071
# recall: 0.333
# f1: 0.3195
# roc_auc: 0.6217

# RF
# accuracy: 0.8931
# precision: 0.5469
# recall: 0.2963
# f1: 0.3842
# roc_auc: 0.7727

# LGBM
# accuracy: 0.9004
# precision: 0.6389
# recall: 0.2664
# f1: 0.3758
# roc_auc: 0.8005

# model  acc    prec   recall  f1     auc
# LR     0.90   0.67   0.22    0.33   0.79
# CART   0.84   0.31   0.33    0.32   0.62
# RF     0.89   0.55   0.30    0.38   0.77
# LGBM   0.90   0.64   0.27    0.38   0.80


# precision önemliyse
# yes dediklerinin kaçı gerçekten açıyor demek. Yüksek precision az boşa arama.
# Çağrı kapasiten sınırlıysa, her arama pahalıysa, elemanın az ise precision istersin.
# Yani doğru kişiyi ara, boşa arama yapma.
#
# recall önemliyse
# gerçekte açacakların kaçını yakaladın demek. Yüksek recall az kaçan müşteri.
# Arama ucuzsa ve derdin büyüme, mümkün olduğunca çok mevduat toplamaksa recall istersin.
# Kaçan her yes kaybedilen müşteri.

# scıle modeller LGBM VE RF.  LR nın cok fazla hıp. opt yok dıgelrıernd daha basrılı sonuclar alınabılır

from sklearn.model_selection import GridSearchCV
lgbm_params = {
    "learning_rate": [0.005, 0.01, 0.02],
    "n_estimators": [500, 1000, 1500],
    "num_leaves": [31, 63]
}
lgbm = LGBMClassifier(random_state=17)
lgbm_gs = GridSearchCV(lgbm, lgbm_params, cv=skf, scoring="roc_auc", n_jobs=-1).fit(X, y)
print(lgbm_gs.best_params_)
print(lgbm_gs.best_score_)

lgbm_final = LGBMClassifier(**lgbm_gs.best_params_, random_state=17)
cv_results = cross_validate(lgbm_final, X, y, cv=skf,
            scoring=["accuracy","precision","recall","f1","roc_auc"])
for m in ["accuracy","precision","recall","f1","roc_auc"]:
    print(m, cv_results["test_"+m].mean().round(4))

# accuracy 0.9009
# precision 0.6533
# recall 0.2584
# f1 0.3699
# roc_auc 0.8052

rf_params = {
    "n_estimators": [200, 500],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 10],
    "max_features": ["sqrt", 0.5]
}

rf = RandomForestClassifier(random_state=17, class_weight="balanced")
rf_gs = GridSearchCV(rf, rf_params, cv=skf, scoring="roc_auc", n_jobs=-1).fit(X, y)
print(rf_gs.best_params_)
print(rf_gs.best_score_)


final_model = LGBMClassifier(**lgbm_gs.best_params_, random_state=17).fit(X, y)
# rastgele 10 müşteri seç
sample = X.sample(10, random_state=1)

pred = final_model.predict(sample)                    # 0/1 tahmin
prob = final_model.predict_proba(sample)[:, 1]        # yes olasılığı
gercek = y.loc[sample.index]                          # gerçek cevap

sonuc = pd.DataFrame({
    "tahmin": pred,
    "yes_olasilik": prob.round(3),
    "gercek": gercek.values
})
print(sonuc)




## GENEL YORUM
# 10 kisinin 9 unu dogru bildi hepsi 0
# tek gercek yes olan satir 2 yi kacirdi
# ama o kisinin olasiligi 0.273 diger hayirlar 0.03 0.14 arasi
# yani model onu aslinda yuksek siraladi sadece 0.5 esiginin altinda kaldigi icin 0 dedi
# recall dusuk olmasinin sebebi tam bu 0.5 esigi azinlik icin fazla kati
# esigi 0.20 ye cekersem bu satiri yes olarak yakalarim recall artar precision duser


