# Vzporedno naključno iskanje v hiperprostoru

## Opis problema

Projekt implementira globalno optimizacijo zveznih funkcij z metodo naključnega vzorčenja. Cilj je poiskati globalni minimum funkcije v večdimenzionalnem hiperprostoru. Ker so izbrane funkcije multimodalne ali nelinearne, so primerne za preprost pristop z velikim številom neodvisnih vzorcev, kar je tudi dobra osnova za paralelizacijo z MPI.

Glavni primer v poročilu je Rastriginova funkcija za dimenzijo $d$:

$$
f(\mathbf{x}) = 10d + \sum_{i=1}^{d}\left(x_i^2 - 10\cos(2\pi x_i)\right)
$$

Globalni minimum je v točki $\mathbf{x} = (0, \dots, 0)$, kjer je $f(\mathbf{x}) = 0$.

Poleg tega implementacija podpira še funkcije `sphere`, `ackley` in `rosenbrock`, kar omogoča širšo primerjavo optimizacijskega problema.

## Implementacija

V mapi so naslednje datoteke:

- `random_search_core.py`: skupne funkcije za generiranje vzorcev, izračun več testnih funkcij (`rastrigin`, `ackley`, `sphere`, `rosenbrock`), delitev dela in izpis rezultatov.
- `random_search_serial.py`: serijska izvedba naključnega iskanja.
- `random_search_mpi.py`: vzporedna izvedba implementacije. Vsak proces obdela svoj blok vzorcev, glavni proces pa po vsakem paketu preveri napredek.
- `benchmark.py`: avtomatiziran zagon za `1, 2, 4, 8, ...` procesov, izračun pospeška in Karp-Flattove metrike `e` ter izvoz v CSV.
- `optimization_visualizer.py`: preprost GUI za prikaz 3D površin funkcij, heatmap matrik vzorčene funkcije in grafov iz `benchmark_results.csv`.
- `requirements.txt`: Python odvisnosti za projekt.

### Ideja paralelizacije

- Celotno število vzorcev ostane enako za vse meritve.
- Vzporedna verzija razdeli število vzorcev med procese z blokovno porazdelitvijo.
- Vsak proces lokalno generira naključne točke in spremlja svoj najboljši rezultat.
- Po vsakem paketu (`--chunk-size`) procesi pošljejo stanje procesu `rank 0`.
- Master iz zbranih rezultatov določi trenutni globalni optimum in izpiše napredek.

To pomeni, da je računsko delo skoraj v celoti lokalno, komunikacija pa se zgodi le ob periodičnem preverjanju napredka.

## Zagon

### 1. Namestitev odvisnosti

```bash
python -m pip install -r requirements.txt
```

Za MPI zagon potrebujete tudi MPI runtime.

### 2. Serijska izvedba

```bash
python random_search_serial.py --samples 2000000 --dimensions 6 --chunk-size 50000
```

Primer z drugo funkcijo:

```bash
python random_search_serial.py --function ackley --samples 2000000 --dimensions 6 --chunk-size 50000
```

### 3. Vzporedna izvedba z MPI

```bash
mpiexec -n 4 python random_search_mpi.py --samples 2000000 --dimensions 6 --chunk-size 50000
```

### 4. Samodejne meritve

```bash
python benchmark.py --process-counts 1 2 4 8 --samples 4000000 --dimensions 6 --repeats 3
```

Za primerjavo druge funkcije lahko dodamo še parameter `--function`, na primer:

```bash
python benchmark.py --function rosenbrock --process-counts 1 2 4 8 --samples 4000000 --dimensions 6 --repeats 3
```

Skript izpiše Markdown tabelo in shrani rezultate v `benchmark_results.csv`. Poleg najboljših vrednosti zdaj beleži tudi razdaljo do znane optimalne točke, kar da dodatno mero kakovosti rešitve.

### 5. GUI za vizualizacijo

```bash
python optimization_visualizer.py
```

GUI omogoča:

- prikaz 3D površine izbrane funkcije,
- prikaz heatmap matrike za 2D rez funkcije,
- direkten zagon benchmarka iz GUI in takojšen prikaz grafov brez ročnega nalaganja CSV,
- tekstovni izpis izseka vzorcene matrike in osnovnih statistik.

V primeru, da želimo slike izvoziti brez odpiranja okna, lahko uporabimo tudi headless način:

```bash
python optimization_visualizer.py --function ackley --dimensions 4 --headless-export exported_plots
```

## Metrike

Za čas pri `p` procesih označimo $T_p$.

Pospešek:

$$
S_p = \frac{T_1}{T_p}
$$

Učinkovitost:

$$
E_p = \frac{S_p}{p}
$$

Karp-Flattova metrika:

$$
e_p = \frac{\frac{1}{S_p} - \frac{1}{p}}{1 - \frac{1}{p}}
$$

Manjša vrednost `e` pomeni boljši približek idealni paralelizaciji. Večja vrednost `e` navadno pomeni, da postajajo pomembni komunikacija, zagonski stroški ali neuravnotežena porazdelitev dela.

## Rezultati meritev

Meritve v nadaljevanju so bile izvedene za funkcijo `rastrigin` z ukazom:

```bash
python benchmark.py
```

| p | mean_time_s | speedup | efficiency | karp_flatt_e | best_value | point_distance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.224450 | 1.0000 | 1.0000 | - | 8.50865167 | 2.02438228 |
| 2 | 0.110176 | 2.0372 | 1.0186 | -0.018259 | 8.50865167 | 2.02438228 |
| 4 | 0.060833 | 3.6896 | 0.9224 | 0.028039 | 8.50865167 | 2.02438228 |
| 8 | 0.033029 | 6.7956 | 0.8494 | 0.025320 | 12.63144884 | 2.68959914 |

## Interpretacija rezultatov

Pri tej nalogi so tipična ozka grla naslednja:

- prepogosto zbiranje stanja na procesu `rank 0`, če je `--chunk-size` premajhen,
- blokirajoča MPI sinhronizacija pri `comm.gather(...)`,
- serializacija Python slovarjev in seznamov pri MPI komunikaciji,
- omejitve pomnilniške prepustnosti in generiranja naključnih števil.

Pri `p = 2` je izmerjeni pospešek `2.0372`, kar je celo nekoliko več od idealne vrednosti `2`. To pomeni superlinearni rezultat, saj je učinkovitost `1.0186`, Karp-Flattova metrika pa je negativna (`-0.018259`). Tak rezultat navadno ni znak popolnoma "boljše od idealne" paralelizacije, ampak posledica merilnega šuma, cache učinkov ali drugih razlik med posameznimi zagoni. Ključna ugotovitev je, da je skaliranje pri dveh procesih zelo dobro in da je komunikacijski overhead pri tej točki še majhen.

Pri `p = 4` je idealni pospešek `4`, izmerjeni pa `3.6896`, kar pomeni odmik približno `7.8 %`. To je še vedno zelo dober rezultat. Učinkovitost `0.9224` in Karp-Flattova metrika `0.028039` kažeta, da dodatni procesi še vedno dobro prispevajo k pohitritvi, čeprav pospešek ni več popolnoma linearen. Na tej točki se začne bolj poznati delež komunikacije in sinhronizacije pri izvajanju.

Pri `p = 8` je idealni pospešek `8`, izmerjeni pa `6.7956`, torej je odmik približno `15.1 %`. Učinkovitost pade na `0.8494`, Karp-Flattova metrika pa znaša `0.025320`. To pomeni, da algoritem tudi pri osmih procesih še vedno dobro skalira, vendar dodatni procesi ne prispevajo več idealno linearno.

Glavno ozko grlo v tej implementaciji je periodičen `comm.gather(...)` v vsaki iteraciji kosa dela. Vsak proces po vsakem `chunk-size` koraku pošlje master procesu slovar s trenutnim stanjem. Ker je `gather` blokirajoč, morajo hitrejši procesi čakati najpočasnejši proces, proces `rank 0` pa mora ob vsakem koraku obdelati vse prispele rezultate. Dodatno se ne prenašajo surovi `numpy` bufferji, ampak Python objekti, kar pomeni še strošek serializacije.

Pri trenutnih default meritvah neuravnotežena porazdelitev dela ni glavni problem, ker je `samples = 2000000` deljivo z `2`, `4` in `8`, zato vsi procesi dobijo skoraj popolnoma enako število vzorcev. To pomeni, da odstopanje od idealnega pospeška ni predvsem posledica slabega load balancinga, ampak predvsem posledica komunikacije, sinhronizacije in dejstva, da z več procesi vsak proces opravi manjši lokalni kos dela, medtem ko MPI overhead ostaja prisoten.

Opazna je tudi razlika v kakovosti najboljših rešitev: pri `8` procesih je bila najboljša najdena vrednost slabša kot pri `1`, `2` in `4` procesih. To ni posledica MPI ozkega grla, ampak dejstva, da gre za stohastično metodo. Vsako število procesov uporabi drugačno razporeditev semena in drugačno zaporedje naključnih točk, zato kakovost minimuma ni nujno monotono povezana s številom procesov.

Če je potreben še boljši pospešek pri večjem številu procesov, je smiselno povečati `--samples` in preizkusiti večji `--chunk-size`, da se zmanjša frekvenca zbiranja stanja na procesu `rank 0`. Dodatna možna izboljšava bi bila tudi, da se namesto Python slovarjev prenašajo bolj kompaktne numerične strukture ali pa da master napredek preverja redkeje.
