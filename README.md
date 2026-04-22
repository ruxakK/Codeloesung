# SMS Spam Analysis

Lösung zum Fallbeispiel HAM/SPAM-Klassifikation.

## Setup

Virtuelle Umgebung erstellen und dann das requirements.txt installieren.

```bash
python -m venv .venv
.venv/Scripts/activate  
pip install -r requirements.txt
```

## Ausführung

Wichtig ist natürlich, dass die Virtual-Environment aktiviert ist (Command: .venv/Scripts/activate)

**Aufgaben 4.1 Klassisches ML & Data Science:**
```bash
python code_spam_analysis_ml.py
```
Plots werden in `output_ml/` gespeichert.

**Aufgabe 4.2 GenAI & LLM:**
```bash
python code_spam_clustering_llm.py
```
Ergebnisse werden in `output_llm/` gespeichert.

Um nicht jedesmal die Embeddings zu erstellen kann der Codeblock von Zeile 44-46 einkommentiert werden.
Somit wird das Embeddingsfile wieder verwertet (`output_llm/embeddings.npy`).
Danach startet das Skript deutlich schneller.

**Optional: OpenAI-Backend** (bessere Embedding-Qualität)
In der Zeile 24 in spam_clustering_llm.py kann die Konstante BACKEND auf "openai" gesetzt werden, um ein OpenAI Embeddings-Modell zu verwenden:
BACKEND = "openai"
Somit wird statt ein lokales Modell ein OpenAI Modell verwendet wenn Sie spam_clustering_llm.py starten. 
Mein privater API-KEY befindet sich im .env-File. 
Sie können gerne diesen verwenden oder ihn mit ihrem eigenen ersetzen. 
OpenAI-Key können Sie mit (wenn Sie einen Account mit Guthaben haben) hier erstellen: 
https://platform.openai.com/settings/organization/api-keys




## Datei-Übersicht

**Wichtig - Alle Files müssen im selben Ordner sein**

| Datei                        | Inhalt                              |
|------------------------------|-------------------------------------|
| `code_spam_analysis_ml.py`   | Aufgaben 4.1.1–4.1.4                |
| `code_spam_clustering_llm.py`| Aufgabe 4.2                         |
| `requirements.txt`           | Dependencies                        |
| `SMSSpamCollection`          | Datensatz                           |
| `.env`                       | Environment-File                    |

## Getestet mit Python 3.12.10


## Notizen zu Lösungen
**4.1.1**
Welche Wörter kommen in den SMS am häufigsten vor?
Siehe Plot output_ml/top_words.png

**4.1.2**
Gibt es markante Unterschiede in der Wortwahl zwischen HAM und SPAM? 
Ja, diese sind zu sehen im Plot output_ml/words_distinctive_ratio.png

SPAM-Nachrichten enthalten sehr oft Wörter aus dem Bereich Werbung, Angebote oder Dringlichkeit. 
Typisch sind zum Beispiel Begriffe wie "free", "call", "urgent" oder "win".

HAM-Nachrichten sind dagegen viel persönlicher und auch mit vielen Abkürzungen wie "gt" oder "ur". 
Hier findet man eher Wörter aus normaler Kommunikation wie "ok", "like", "love" oder "got".

Insgesamt kann man sagen, dass SPAM stärker auf Aufmerksamkeit und Aktionen ausgelegt ist, 
während HAM normale Kommunikation darstellt. 

**4.1.3**
Welche Wortgruppen (z. B. Bigrams/Trigrams) treten besonders häufig gemeinsam auf?
Siehe Plot in output_ml/bigrams.png und output_ml/trigrams.png

**4.1.4**
Textrepräsentation:
Die SMS werden mit TF-IDF dargestellt (einzelne Wörter und Wortpaare, max. 10.000 Features). Dabei wird nicht nur gezählt, wie oft ein Wort vorkommt, 
sondern wie wichtig es insgesamt ist. 
Wortpaare wie „free entry“ oder „call now“ helfen zusätzlich, typische SPAM-Muster zu erkennen.

Modell:
Ich verwende Logistic Regression. Das Modell ist gut verständlich, weil man sehen kann, welche Wörter für SPAM sprechen. 
Außerdem funktioniert es zuverlässig für Textdaten. 
Alternativen wären Naive Bayes (einfach und schnell) oder LinearSVC (oft ähnlich gut oder etwas besser).

Evaluierung:
Die Daten werden in 80 % Training und 20 % Test aufgeteilt, wobei die Verteilung von HAM und SPAM gleich bleibt. 
Zur Bewertung nutze ich einen Classification Report. 
Wichtig ist vor allem der F1-Score für SPAM, weil die Klassen ungleich verteilt sind und Accuracy allein nicht ausreicht.

Siehe Plot output_ml/confusion_matrix.png für Klassifizierungsergebnis.

**4.2**
Verwendete APIs, Modelle und Bibliotheken:
Für die Embeddings stehen zwei Backends zur Verfügung. Das lokale Modell `sentence-transformers/all-MiniLM-L6-v2` läuft ohne API-Key und wird beim ersten Start automatisch heruntergeladen (~90MB). Als Alternative kann das OpenAI-Modell `text-embedding-3-small` verwendet werden, das qualitativ besser ist und speziell für kurze Texte optimiert wurde. Für Dimensionsreduktion wird `umap-learn` und für das Clustering `hdbscan` verwendet.

Ansatz:
Jede SMS wird zunächst in einen Embedding-Vektor umgewandelt, der die semantische Bedeutung des Textes repräsentiert. Anschließend reduziert UMAP die Vektoren in zwei Schritten: einmal auf 50 Dimensionen für das Clustering, und separat auf 2 Dimensionen für die Visualisierung. Direkt auf 2D zu clustern wäre ein Fehler, da dabei zu viel semantische Information verloren geht. HDBSCAN gruppiert dann die 50D-Vektoren in Cluster, ohne dass eine Cluster-Anzahl vorab festgelegt werden muss.

Ergebnis:
Der Output-Plot (`output_llm/cluster_plot.png`) zeigt zwei Ansichten nebeneinander: links die räumliche Trennung von HAM und SPAM, rechts die gefundenen thematischen Cluster. SPAM-Nachrichten bilden dabei erwartungsgemäß dichte, klar abgegrenzte Cluster, da sie oft template-artig aufgebaut sind. HAM-Nachrichten streuen breit, was die Diversität alltäglicher Kommunikation widerspiegelt.


