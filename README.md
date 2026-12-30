# Who changed my mix? (wersja skrócona)

Polski | [English](README.en.md)

Program przechowuje historię wersji utworu, dowodzi, kto zrobił każdą z nich, i mówi, co zmieniono między dwiema wersjami. Dowody są zapisane w blockchainie, a dźwięku słucha worker AI.

To jest **wersja skrócona** projektu: tylko działający kod, napisany tak prosto, jak umieliśmy. [Pełna wersja](https://github.com/ArseniMokhau/Who-Changed-My-Mix) (tag `v1.0-submission`) zawiera też trening modelu, wszystkie eksperymenty i długie przewodniki. Na tych samych plikach testowych obie dają te same wyniki.

Projekt powstał w ramach Zespołowego Projektu Badawczego na Politechnice Gdańskiej. To prototyp, który działa na jednym komputerze.

## Uruchomienie

Potrzebny jest [Docker Desktop](https://www.docker.com/products/docker-desktop/).

1. Uruchom w tym folderze:

   ```bash
   docker compose up -d --build
   ```

2. Otwórz http://localhost:3001.

Pierwsze budowanie trwa kilka minut. `docker compose logs -f api ai-worker` pokazuje, co się dzieje, a `docker compose down` zatrzymuje wszystko.

Następnym razem wystarczy `docker compose up -d`. `--build` jest potrzebne tylko po zmianie kodu: podmienia też kontener łańcucha i łańcuch zaczyna od zera.

Dwie rzeczy są opcjonalne:

- **[Ollama](https://ollama.com)** układa tekst porównań. Zainstaluj ją, uruchom raz `ollama pull qwen3.5:4b` i zostaw włączoną. Bez niej dostaniesz stałe zdania.
- **Portfel w przeglądarce**, na przykład MetaMask, podpisuje nowe wersje. Można też podpisywać z wiersza poleceń, zobacz niżej.

## Jak to działa

```text
 Panel (:3001) ──► API (:3000) ──► PostgreSQL   listy utworów, wersji i wyników
                     │   ▲    ├──► SeaweedFS    same pliki
                     │   │    ├──► blockchain   dowody: skrót, autor, rodzice, czas
                     ▼   │    └──► Ollama       opcjonalnie, układa tekst porównań
                   Redis │
                     │   │ wyniki
                     ▼   │
                   worker AI
```

- **Rejestracja wersji.** API zapisuje plik. Autor podpisuje jego skrót portfelem, a API wysyła podpis do kontraktu, który go sprawdza.
- **Sprawdzenie pliku.** API szuka skrótu pliku w łańcuchu i mówi, która to wersja, kto ją podpisał i gdzie jest w historii. Mówi też, czy zapisane pliki i teksty w bazie danych są nadal takie, jakie podpisał autor.
- **Porównanie dwóch wersji.** Worker dopasowuje dźwięki do siebie, rozdziela instrumenty, mierzy każdy z nich i nazywa zmiany. Tekst może ułożyć model językowy, ale worker porównuje każde zdanie z pomiarami.
- **Weryfikacja pliku.** API szuka pliku wśród zarejestrowanych oryginałów, a sieć neuronowa słucha, czy zmieniono prędkość lub wysokość dźwięku.

## Który plik za co odpowiada

**`BLOCKCHAIN/`**: `contracts/AudioRegistry.sol` to kontrakt, a `scripts/deploy.ts` umieszcza go w łańcuchu.

**`API/main-api/src/`** (NestJS). W każdym folderze `controller` odpowiada na zapytania, `service` wykonuje pracę, `entity` to tabela w bazie, a `dto` to odpowiedź.

| Folder | Co robi |
|---|---|
| `versions/` | Utwory, wersje, ich historia, podpisy i sprawdzenie pliku |
| `comparisons/` | Porównania i pytanie do modelu językowego |
| `songs/` | Zarejestrowane oryginały |
| `audio/` | „Verify a file” |
| `worker/` | Czy worker AI działa |
| `blockchain/` | Wszystko, co łączy się z łańcuchem |
| `storage/` | Wszystko, co łączy się z magazynem plików |

**`AI/ai-worker/`** (Python)

| Plik | Co robi |
|---|---|
| `main.py` | Czeka na zadania i wysyła odpowiedzi do API |
| `heartbeat.py` | Co kilka sekund daje znać, że worker działa |
| `comparison_job.py` | Jedno porównanie od początku do końca |
| `alignment.py`, `compare.py` | Dopasowują dwa dźwięki; znajdują cięcia, tempo i wysokość |
| `stems.py` | Rozdziela perkusję, bas, wokal i resztę |
| `measures.py`, `loudness.py` | Mierzą głośność, barwę, kompresję i pogłos |
| `clues.py`, `classify.py`, `rules.json` | Zamieniają pomiary na nazwy zmian |
| `report.py` | Składa wynik w całość |
| `facts.py`, `describe.py`, `check_text.py` | Zamieniają wynik na zdania i sprawdzają model językowy |
| `detection_job.py`, `detector.py`, `model.py` | Sieć neuronowa używana w „Verify a file” |

**`FRONTEND/frontend/src/`** (Next.js): `app/` zawiera strony, `components/` ich elementy, `api/` wszystkie zapytania do API, a `lib/` reguły niezależne od ekranu.

## Wiersz poleceń

Gdy projekt działa, z Node.js 22.13 lub nowszym i po `npm install` w `API/main-api`:

```bash
cd API/main-api
npm run wcmm -- tracks
npm run wcmm -- history <id utworu>
npm run wcmm -- check <plik>
npm run wcmm -- compare <id wersji> <id wersji lub plik>
npm run wcmm -- register <plik> --track "Mój utwór" --type mix --author "Ania"
```

`register` podpisuje kluczem prywatnym ze zmiennej `WCMM_PRIVATE_KEY`. Klucz nigdy nie opuszcza komputera.

## Testy

| Folder | Polecenia |
|---|---|
| `BLOCKCHAIN` | `npm install` · `npm test` |
| `API/main-api` | `npm install` · `npm test` · `npm run lint` (część testów wymaga [FFmpeg](https://ffmpeg.org)) |
| `AI/ai-worker` | `pip install -r requirements.txt -r requirements-dev.txt` · `python -m pytest` · `python -m ruff check .` (Python 3.14) |
| `FRONTEND/frontend` | `npm install` · `npm test` · `npm run lint` · `npm run build` |

Testy frontendu uruchamiaj z PowerShella lub cmd. W Git Bash mogą się nie udać przez małą literę dysku w ścieżce.

## Czego program nie potrafi

- **Program może się mylić.** Na 25 utworach zachowanych na ostatni test podał dokładną listę zmian dla 81% par z jedną zmianą. Gdy kilka rzeczy zmieniono naraz, nazwał tylko około 64% z nich. Te wersje zrobił komputer, a nie studio. Cięcie 0,1 s często nazywa zmianą tempa.
- **Kopia, którą tylko zapisano ponownie, może wyglądać na zmienioną.** Na 25 utworach z MUSDB18 porównanie oznaczyło 2,5% takich kopii (5 z 200), ale na 100 utworach z RWC 19,7% z 700, głównie MP3 i Opus.
- **„Verify a file” nie wykrywa wielu zmian.** W ostatnim teście na 100 nowych utworach znalazł od 18% do 76% zmian, zależnie od narzędzia, którym je zrobiono. „No signs found” nie dowodzi, że plik jest oryginałem.
- **Podpis dowodzi konta, a nie osoby.** Nazwa autora to tylko tekst.
- **Łańcuch jest lokalny i testowy.** Istnieje tylko w pamięci i po restarcie, na przykład komputera, zapomina wszystko. Starsze wersje mają wtedy stan `CHAIN_MISMATCH`. Aby zacząć od pustego systemu, uruchom `docker compose down -v` i `docker compose up -d`. To usuwa wszystkie zarejestrowane utwory i wersje. Klucze łańcucha są publiczne, więc nie używaj tych ustawień do niczego prawdziwego.

## Dane

Model trenowano na zbiorze [MUSDB18](https://sigsep.github.io/datasets/musdb.html) (Z. Rafii, A. Liutkus, F.-R. Stöter, S. I. Mimilakis, R. Bittner, 2017, [doi:10.5281/zenodo.1117372](https://doi.org/10.5281/zenodo.1117372)), wyłącznie w celach edukacyjnych. W repozytorium nie ma utworów. Wytrenowane wagi są w [AI/ai-worker/weights](AI/ai-worker/weights/README.md) i udostępniamy je na licencji [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), wyłącznie do użytku edukacyjnego i niekomercyjnego.
