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

### Algoritemska shema manager-worker

V implementaciji je komunikacija organizirana po principu manager-worker, pri čemer je `rank 0` hkrati manager in tudi eden od worker procesov.

```mermaid
flowchart TD
	A[Zagon MPI programa] --> B[Inicializacija MPI: COMM_WORLD, rank, size]
	B --> C[Blokovna delitev vzorcev med vse procese]
	C --> D0[Rank 0: manager + worker]
	C --> D1[Rank 1..p-1: worker procesi]
	D0 --> E[Vsak proces lokalno generira točke in računa lokalni minimum]
	D1 --> E
	E --> F[Po vsakem chunk-size koraku vsi procesi pošljejo progress_snapshot z gather]
	F --> G[Rank 0 zbere stanja vseh procesov]
	G --> H[Rank 0 določi trenutni globalni minimum in izpiše napredek]
	H --> I{Je lokalno delo končano?}
	I -->|Ne| E
	I -->|Da| J[Končni gather in reduce časa]
	J --> K[Rank 0 izpiše končni rezultat]
```

Odgovornosti procesov so naslednje:

- `rank 0`: obdela svoj blok vzorcev, periodično prejema lokalna stanja vseh procesov, določa trenutni globalni minimum, izpisuje napredek in na koncu izpiše skupni rezultat ter čas.
- `rank 1..p-1`: obdelajo svoj dodeljeni blok vzorcev, spremljajo lokalni minimum in po vsakem paketu pošljejo stanje procesu `rank 0`.
- vsi procesi: sodelujejo pri blokovni delitvi dela, lokalnem izračunu, kolektivni komunikaciji `gather` ter pri končnem `reduce` za merjenje skupnega MPI časa.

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

Primer z dodatnim gradientnim spustom za vsak vzorec:

```bash
python random_search_serial.py --function sphere --samples 2000000 --dimensions 6 --chunk-size 50000 --descent-steps 25 --learning-rate 0.05
```

### 3. Vzporedna izvedba z MPI

```bash
mpiexec -n 4 python random_search_mpi.py --samples 2000000 --dimensions 6 --chunk-size 50000 --descent-steps 25 --learning-rate 0.05
```

### 4. Samodejne meritve

```bash
python benchmark.py --process-counts 1 2 4 8 --samples 4000000 --dimensions 6 --repeats 3 --descent-steps 25 --learning-rate 0.05
```

Za primerjavo druge funkcije lahko dodamo še parameter `--function`, na primer:

```bash
python benchmark.py --function rosenbrock --process-counts 1 2 4 8 --samples 4000000 --dimensions 6 --repeats 3
```

Parametra `--descent-steps` in `--learning-rate` omogočata hibridni pristop: najprej naključno vzorčenje, nato pa lokalni gradientni spust za vsako vzorčeno točko. Privzeta vrednost `--descent-steps 0` ohrani prvotno čisto naključno iskanje.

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

Meritve v nadaljevanju so bile izvedene za funkcijo `rastrigin` na računalniku s procesorjem Intel Core i7-11850H z ukazom:

```bash
python benchmark.py
```

| p | mean_time_s | speedup | efficiency | karp_flatt_e | best_value | point_distance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 15.3422 | 1.0000 | 1.0000 | - | 7.4135 | 1.6891 |
| 2 | 9.1426 | 1.6781 | 0.8391 | 0.1918 | 7.4135 | 1.6891 |
| 4 | 5.5282 | 2.7752 | 0.6938 | 0.1471 | 7.4135 | 1.6891 |
| 8 | 4.2749 | 3.5889 | 0.4486 | 0.1756 | 7.4135 | 1.6891 |


![image](graphs.png)

## Interpretacija rezultatov

Pri tej nalogi so tipična ozka grla naslednja:

- prepogosto zbiranje stanja na procesu `rank 0`, če je `--chunk-size` premajhen,
- blokirajoča MPI sinhronizacija pri `comm.gather(...)`,
- serializacija Python slovarjev in seznamov pri MPI komunikaciji,
- omejitve pomnilniške prepustnosti in generiranja naključnih števil.

Meritve kažejo naslednje:

- Pri `p = 2` je izmerjeni pospešek `1.6781`, kar je manj od idealne vrednosti `2`. Učinkovitost je `0.8391`, Karp-Flattova metrika pa `0.1918`. To pomeni, da je skaliranje še vedno dobro, vendar se že pri dveh procesih pozna določen overhead zaradi komunikacije in sinhronizacije.

- Pri `p = 4` je izmerjeni pospešek `2.7752` (idealno bi bilo `4`), učinkovitost `0.6938`, Karp-Flattova metrika `0.1471`. To pomeni, da dodatni procesi še vedno prispevajo k pohitritvi, vendar je odmik od idealnega že večji, predvsem zaradi večje pogostosti komunikacije in sinhronizacije.

- Pri `p = 8` je izmerjeni pospešek `3.5889` (idealno bi bilo `8`), učinkovitost `0.4486`, Karp-Flattova metrika `0.1756`. Skaliranje je tu že precej manj učinkovito, kar pomeni, da overhead komunikacije in sinhronizacije postane glavni omejitveni dejavnik.

Opazimo, da je vrednost Karp-Flattove metrike `e` pri več procesih še vedno relativno nizka, kar pomeni, da je paralelizacija učinkovita, a ne več blizu idealne. Razlog za to je predvsem v naravi komunikacije in sinhronizacije v MPI, ki postane pomembnejša z večanjem števila procesov.

Kakovost najboljših najdenih rešitev (stolpec `best_value` in `point_distance`) ostaja enaka za vse število procesov, kar pomeni, da paralelizacija ne vpliva na kakovost rezultata, temveč predvsem na čas izvajanja.

Če želimo boljši pospešek pri več procesih, je priporočljivo povečati število vzorcev (`--samples`) in/ali velikost paketa (`--chunk-size`), da zmanjšamo pogostost komunikacije. Dodatno bi lahko izboljšali prenos podatkov z uporabo bolj kompaktnih numeričnih struktur namesto Python slovarjev.
