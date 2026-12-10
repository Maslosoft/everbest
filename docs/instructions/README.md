# Maslosoft EverBest — prompty implementacyjne dla Codexa

Gotowy plan budowy niewielkiego pakietu open source do zachowywania najlepszego modelu Keras między treningami, trwałego zapisu metryk oraz wybierania najlepszych modeli.

**Etapy 00010–00060 są zaimplementowane.** Pakiet udostępnia [typy i schemat rekordów](../core-contracts.md), [lokalny magazyn checkpointów](../checkpoint-store.md), [ewaluację i wczytywanie modeli](../evaluation.md), [ochronę najlepszego modelu między treningami](../persistent-early-stopping.md) oraz [ranking modeli według wspólnej metryki](../model-ranking.md). [Przygotowanie wydania](../release.md) opisuje testowane konfiguracje, weryfikację paczek i czynności przed publikacją. Prompty są po angielsku, a poniższa instrukcja jest po polsku.

## Nazwa

- Projekt: **Maslosoft EverBest**.
- Dystrybucja: `maslosoft-everbest`.
- Import: `maslosoft_everbest`.
- Główny callback: `PersistentEarlyStopping`.

EverBest oznacza zachowywanie najlepszego porównywalnego checkpointu także między osobnymi uruchomieniami treningu. Nazwa nie jest zarezerwowana na PyPI; sprawdzenie dostępności przed publikacją należy do przygotowania wydania. Jeśli repozytorium powstało już pod inną nazwą, Codex ma zachować jego ustaloną tożsamość i konsekwentnie dostosować nazwy.

## Uruchamianie

Umieść cały katalog z tymi plikami w docelowym repozytorium, np. w `prompts/everbest/`. Nie kopiuj go do repozytorium BinTradera, jeżeli zamierzasz budować osobną bibliotekę — docelowym miejscem jest checkout nowego pakietu.

Uruchamiaj po jednym etapie, w poniższej kolejności. Każdy etap ma zależności, testy, kryteria akceptacji i obowiązek raportowania faktycznie wykonanych sprawdzeń.

| Etap | Plik | Wynik |
| --- | --- | --- |
| 1 | `00010.package-foundation-and-contracts.md` | Struktura pakietu, typowane kontrakty, konfiguracja i granica zależności od TensorFlow. |
| 2 | `00020.transactional-checkpoint-store.md` | Przechowywanie wersji modeli, przyjmowanie istniejących plików, spójny zapis i obsługa przerwania operacji. |
| 3 | `00030.evaluate-and-maybe-evaluate.md` | Wymagana ewaluacja, warunkowa ewaluacja i ładowanie modelu z kompletnymi metrykami. |
| 4 | `00040.persistent-early-stopping.md` | Kompozycja EarlyStopping i ochrony najlepszego checkpointu między treningami. |
| 5 | `00050.model-ranking-and-cross-run-regressions.md` | Ranking 10 z 20, ładowanie wybranych wersji i testy całego przepływu. |
| 6 | `00060.documentation-ci-and-release.md` | Dokumentacja, przykłady, CI oraz sprawdzenie paczek wheel/sdist do późniejszego wydania. |

Przykładowa wiadomość do Codexa:

```text
Read every applicable AGENTS.md, then read prompts/everbest/API-CONTRACT.md
and prompts/everbest/00010.package-foundation-and-contracts.md.
Implement only this stage in the current repository. Preserve unrelated work.
Run its required checks and report exact results and anything NOT RUN.
Do not implement later stages or publish the package.
```

W kolejnych uruchomieniach zmieniaj nazwę pliku etapu. Ścieżka `prompts/everbest/` jest przykładowa — użyj faktycznej lokalizacji.

Jeżeli w repozytorium jest już konwencja oznaczania zrealizowanych promptów pierwszą linią `IMPLEMENTED`, prompty pozwalają na taki znacznik dopiero po przejściu wymaganych sprawdzeń. Pominięte lub niedostępne sprawdzenie ma być oznaczone `NOT RUN`, a nie ukryte pod deklaracją sukcesu.

## Najważniejsze ustalenia

### Dwa osobne wywołania ewaluacji

`evaluate()` zawsze wykonuje ocenę konkretnego zapisanego checkpointu i zapisuje pełen wynik. Służy też do świadomego odświeżenia metryk.

`maybe_evaluate()` sprawdza metryki tego samego checkpointu i tej samej definicji ewaluacji. Gdy poprawny zapis istnieje, zwraca go bez uruchamiania TensorFlow/Keras, wczytywania modelu, przygotowania danych, przeliczania, przepisywania JSON-a czy zmiany znacznika czasu. Gdy zapisu dla takiego klucza nie ma, wykonuje ewaluację i zapis.

Istnienie pliku nie wystarcza: obce, uszkodzone lub nieobsługiwane metadane powodują jawny błąd. Zmiana zbioru/protokołu oznacza nowy klucz ewaluacji. Zmienione bajty checkpointu, który miał być niezmienny, oznaczają błąd integralności.

### Dane dopiero wtedy, kiedy są potrzebne

Ewaluacja przyjmuje `data_factory`, czyli funkcję przygotowującą `EvaluationData`. Na trafieniu w istniejące metryki ta funkcja nie jest wywoływana. Dlatego zwykłe uruchomienie aplikacji nie musi budować wielkiego zbioru walidacyjnego tylko po to, żeby stwierdzić, że JSON już istnieje.

### Istniejące modele bez retrainingu

`ModelStore.adopt()` jednorazowo kopiuje istniejący plik `.keras` do kontrolowanego magazynu wersji, pozostawiając oryginał. `load()` automatycznie uzupełnia brakujące metryki i zwraca `ModelArtifact`, który ma zarówno model, jak i jego pasujący rekord ewaluacji. Na trafieniu dane walidacyjne nie są wymagane. Przy brakujących metrykach i braku dostawcy danych ładowanie kończy się czytelnym błędem.

### Osobne zasady zatrzymania i zapisu

Standardowy `EarlyStopping` odpowiada za postęp w bieżącym `fit()`. Osobna logika zapisuje nowy checkpoint tylko przy ścisłej poprawie względem dotychczasowego modelu ocenionego w tym samym kontekście.

`min_delta` i `start_from_epoch` dotyczą zatrzymywania. Mniejsza, ale rzeczywista poprawa nadal może zostać zapisana; dobra epoka rozgrzewkowa również. Remis pozostawia poprzedni model. Nie używamy historycznej metryki jako sztucznego zamiennika wewnętrznych pól EarlyStopping.

Po `fit()` jawnie wczytujesz wybrany pełny checkpoint i przypisujesz nowy obiekt modelu. To przywraca również zapisany stan optymalizatora, jeśli model był skompilowany i stan został zapisany. Samo przestawienie wag w obiekcie trenowanym dalej nie zapewnia tego efektu.

### Spójność po przerwaniu zapisu

Nowa wersja modelu i jej metryki muszą być gotowe, zanim zmieni się wskaźnik na wybrany checkpoint. Nie traktujemy dwóch kolejnych nadpisań osobnych plików jako jednej atomowej operacji. Poprzednie zatwierdzone wersje pozostają dostępne; w pierwszej wersji nie ma automatycznego usuwania historii.

### Mała biblioteka

Zakres to lokalne pliki, typowane rekordy, ewaluacja, callback oraz ranking. Nie ma serwera, bazy danych, MLflow, integracji z giełdą, kalibracji pewności ani warstwy obsługi wszystkich frameworków. Sam pakiet bazowy nie wymusza TensorFlow; integracja może korzystać z wersji już przygotowanej przez projekt albo z opcjonalnego extra `tensorflow`.

## Pliki pomocnicze

- `API-CONTRACT.md` zawiera wspólny kontrakt i przykładowe docelowe API.
- `SOURCES.md` wskazuje oficjalną dokumentację i zasady weryfikacji.
- Wersja zbiorcza `maslosoft-everbest-all-prompts.md`, dostarczona obok ZIP-a, zawiera tę instrukcję, cały kontrakt, źródła i wszystkie etapy w jednym pliku.

## Granice zadania

Prompty polecają wykonać implementację w docelowym checkoutcie i przygotować ją do przeglądu. Nie upoważniają do publikacji w PyPI, tworzenia publicznego repozytorium, zmiany jego widoczności ani modyfikowania aplikacji korzystających z biblioteki.

Licencja i właściciel praw mają pochodzić z istniejącego repozytorium lub decyzji właściciela. MIT jest propozycją dla nowego projektu. Brak takiej decyzji blokuje deklarację gotowości do publicznego wydania, ale nie powinien zatrzymywać niezależnej implementacji, testów i budowania paczek.
