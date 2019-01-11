Machine Learning für Predictiv Maintenance:
## Intro:
Machine Learning (ML) ist kein neue Technologie, doch im praktischen Einsatz spielt es erst jetzt eine wichtige Rolle. Machine Learning ist eine Form künstlicher Intelligenz, mit der ein System aus Erfahrung Wissen generiert. Dabei wird aus Beispielen gelernt und dann daraus verallgemeinert. Wichtigste Voraussetzung für lernende Systeme und entsprechende Algorithmen sind ausreichende Rechenkapazitäten und der Zugriff auf riesige Datenmengen oder Sensordaten handelt. Sie sind für das Training der Algorithmen und die Modellbildung unverzichtbar und sie stehen mit Public- und Private-Cloud-Infrastrukturen zur Verfügung.
![](https://data-science-blog.com/wp-content/uploads/2017/06/machine-learning-header.png)
## Machine Learning:
Machine Learning ist eine Datenanalysemethode, die es Computern ermöglicht, eine Fähigkeit zu erwerben, aus Erfahrungen zu lernen. Algorithmen des maschinellen Lernens verwenden Berechnungsmethoden, um Informationen direkt aus Daten zu "lernen", ohne eine bestimmte Gleichung als Modell zu verwenden. ML-Algorithmen helfen den Menschen, Muster in vorhandenen Datenbeständen zu erkennen, Vorhersagen zu treffen oder Daten zu klassifizieren. Mit mathematischen Modellen können neue Erkenntnisse auf Grundlage dieser Muster gewonnen werden. Allerdings geht es nicht bei Machine Learning  darum, dass die Beispiele auswendig gelernt würden. Vielmehr werden Muster aus den Daten erkannt und Programmverhalten daran angepasst. 
Machine Learning oder maschinelles Lernen ist eine Bezeichnung, die dank industrieller Trends wie der Industrie 4.0, Smart Grid oder dem autonomen Fahrzeug zur neuen Blüte verhilft[1]. Machine Learning ist nichts Neues und die Algorithmen sind teilweise mehrere Jahrzehnte alt. Dennoch ist Machine Learning ein Innovationsinstrument, denn während früher nur abstrakte Anwendungen, mit vornehmlich wissenschaftlichen Hintergrund, auf maschinellem Lernen setzten, finden entsprechende Algorithmen Einzug in alltägliche industrielle bzw. geschäftliche, medizinische und gesellschaftsorientierte Anwendungen. Machine Learning erhöht demnach sowohl unseren Lebensstandard als auch unsere Lebenserwartung[2].

### Machine Learning vs AI
Künstliche Intelligenz (KI) ist ein Begriff, der in der Wissenschaft noch viel diskutiert wird. Wo beginnt die künstliche Intelligenz, wann entsteht die natürliche Intelligenz, und was ist Intelligenz überhaupt? Wenn diese Wortkombination künstliche Intelligenz auftaucht, denken die meisten Hörer an Filme wie Terminator von James Cameron oder KI von Steven Spielberg. Diese Filme wecken Erwartungen (und Ängste), dass wir mit unseren selbstlernenden Systemen bei weitem nicht Schritt halten können. Künstliche Intelligenz sollte als vorsichtig angesehen werden[3].
Machine Learning ist ein Zweig der künstlichen Intelligenz und eine Sammlung mathematischer Verfahren zur Mustererkennung, die entweder durch allgemeine Prinzipien (Finden von Gemeinsamkeiten oder relativen Grenzen)[unbeaufsichtigtes Lernen] oder durch die Bildung eines Algorithmus als Verbindung zwischen Input und gewünschtem Output aus Trainingsdaten funktioniert.
### Machine Learning vs Deep Learning
Deep Learning ist eine spezielle Form des maschinellen Lernprozesses, die in den kommenden Jahren zum Standard werden dürfte. Dabei handelt es sich um künstliche neuronale Netze, manchmal auch verschachtelte "konventionelle" Verfahren, die einerseits mehrere Ebenen bilden (versteckte Schichten eines neuronalen Netzes) und andererseits viel komplexere Zusammenhänge erlernen können, was den Begriff Deep Learning rechtfertigt[3].

### Machine Learning vs Data Mining
Unter Data Mining versteht man die Gewinnung von Wissen aus noch nicht oder nur unzureichend erforschten Daten. Unüberwachte Methoden des maschinellen Lernens, einschließlich einiger Methoden aus Clustering und Dimensionsreduktion, dienen ausdrücklich dem Zweck des Data Mining. Das sind Methoden, die uns Menschen helfen, vielfältige und große Datenmengen leichter interpretieren zu können. Machine Learning bietet jedoch viel mehr als nur Data Mining[3].

## Überwachtes vs unüberwachtes Machine Learning: 
Machine-Learning-Algorithmen werden hauptsächlich unterteilt in sogenanntes „überwachtes“ (engl. „assisted“) Lernen und „unüberwachtes“ („unassisted“) Lernen. Der Unterschied liegt in der Vorgehensweise: Mit überwachten Algorithmen ist das System bereits mit den Ergebnissen vertraut. Das System lernt dann, wie bei der Regression oder Klassifizierung, die Eingaben entsprechend dem trainierten Lösungsraum auf Basis der gegebenen Daten zu klassifizieren[4]. Unüberwachte Algorithmen bauen jedoch unabhängig voneinander ein Modell auf, das auf den Eingaben basiert und versucht, die Eingaben so genau wie möglich vorherzusagen. Klassifizierungen sind nicht gegeben, sondern werden vom System unabhängig entwickelt, eine der am häufigsten verwendeten und bekanntesten Methoden sind Clustering-Algorithmen.

### überwachtes maschinelles Lernen
Wenn ein Modell anhand von mit dem Ergebnis gekennzeichneter Trainingsdaten erlernt werden soll, handelt es sich um überwachtes Lernen. Die richtige Antwort muss während der Trainingsphase also vorliegen und der Algorithmus muss die Lücke zwischen dem Input (Eingabewerte) und dem Output (das vorgeschriebene Ergebnis) füllen.
Die Überwachung bezieht sich dabei nur auf die Trainingsdaten. Im produktiven Lauf wird grundsätzlich nicht überwacht und das Lernen könnte sich auf neue Daten in eine ganz andere Richtung entwickeln, als dies mit den Trainingsdaten der Fall war. Eine besondere Form des überwachten Lernens ist die des bestärkenden Lernens. Bestärkendes Lernen kommt stets dann zum Einsatz, wenn ein Endergebnis noch gar nicht bestimmbar ist, jedoch der Trend hin zum Erfolg oder Misserfolg erkennbar wird (beispielsweise im Spielverlauf – AlphaGo von Google Deepmind soll bestärkend trainiert worden sein). In der Trainingsphase werden beim bestärkenden Lernen die korrekten Ergebnisse also nicht zur Verfügung gestellt, jedoch wird jedes Ergebnis bewertet, ob dieses (wahrscheinlich) in die richtige oder falsche Richtung geht (Annäherungslernen)[4].
Zu den überwachten Lernverfahren zählen alle Verfahren zur Regression oder Klassifikation, beispielsweise mit Algorithmen wir k-nearest-Neighbour, Random Forest, künstliche neuronale Netze, Support Vector Machines oder auch Verfahren der Dimensionsreduktion wie die lineare Diskriminanzanalyse

![](https://data-science-blog.com/wp-content/uploads/2017/07/ueberwachtes-maschinelles-lernen-prozess-modell.png)
 
### unüberwachtes maschinelles Lernen
Beim unüberwachten Lernen haben wir es mit nicht mit gekennzeichneten Daten zu tun, die möglichen Antworten/Ergebnisse sind uns gänzlich unbekannt. Folglich können wir den Algorithmus nicht trainieren, indem wir ihm die Ergebnisse, auf die er kommen soll, im Rahmen einer Trainingsphase vorgeben (überwachtes Lernen), sondern wir nutzen Algorithmen, die die Struktur der Daten erkunden und für uns Menschen sinnvolle Informationen aus Ihnen bilden. Wenn nicht, denn häufig bleibt es beim Versuch, denn der Erfolg ist nicht garantiert[4].
Unüberwachte Verfahren des maschinellen Lernens dienen dem Data Mining, also der Erkennung von Inhalten in Daten anhand von sichtbar werdenden Strukturen. Die Verfahren müssen nicht unbedingt mit Datenvisualisierung arbeiten, oft ist das aber der Fall, denn erst die visuellen Strukturen ermöglichen unseren menschlichen Gehirnen die Daten in einen Kontext zu bringen. Mir sind zwei Kategorien des unüberwachten Lernens bekannt, zum einem das Clustering, welches im Grunde ein unüberwachtes Klassifikationsverfahren darstellt, und zum anderen die Dimensionsreduktion PCA (Hauptkomponentenanalyse). Es gibt allerdings noch andere Verfahren, die mir weniger vertraut sind, beispielsweise unüberwacht lernende künstliche neuronale Netze, die Rauschen lernen, um Daten von eben diesem Rauschen zu befreien.
# Predictive maintenance
Predictive Maintenance (PdM) hat sich als primärer Anwendungsfall für fortgeschrittene Analysen herausgestellt, da Hersteller eine höhere Betriebseffizienz und Produktivität anstreben und auf technologische Innovationen wie das Internet der Dinge (IoT) und Edge Computing reagieren.Eine zuverlässige Vorhersage der zukünftigen Ereignisse ist Bestandteil jeden Predictive Maintenance Systems. Ein wichtiger Schlüssel liegt in den Mustern vergangener Ereignisse. Die Erkennung komplexer Muster sowie deren Eigendynamik und Trends sind das Spielfeld des von uns entwickelten Systems[5].
Vorausschauende Instandhaltungstechniken dienen dazu, den Zustand der Betriebsmittel zu bestimmen, um vorherzusagen, wann ein Ausfall eintreten oder eine Wartung erforderlich sein wird. Im Idealfall sind sie auch in der Lage, Fehlerbilder prädiktiv zu erkennen. Das ultimative Ziel ist es, Kosteneinsparungen gegenüber einer planmäßigen vorbeugenden Wartung oder einer ungeplanten reaktiven Wartung zu erzielen, was dazu führen kann, dass Maschinen in kritischen Zeiten nicht verfügbar sind.

![](https://mapr.com/blog/predictive-maintenance-success-with-ai-ml/assets/maintenance-wide.png)

Durch Prädiktive Wartung »Predictive Maintenance« lassen sich Wartungsintervalle durch individuelle Ermittlung der Lebensdauer optimieren. Hierdurch wird die Betriebsdauer von Anlagen maximiert, da Wartungsaufwände rechtzeitig bei prognostiziertem Bedarf geplant werden[6]:
* Rechtzeitiges Erkennen von Anomalien in der Anlage oder der Leistung
* Identifizieren von Ursachen ungeplanter Ausfälle/Fehler
* Planbares Schätzen der Restlebensdauer von Anlagen und Komponenten
* Zuverlässiges Vorhersagen des Ausfalls in naher Zukunft
* Effizientes Planen von anstehenden Wartungsaktionen
# Maschinelles Lernen für die prädiktive Wartung
Die zunehmende Verfügbarkeit von Daten verändert die Entscheidungsfindung in der Industrie in wichtigen Bereichen wie Terminplanung, Instandhaltungsmanagement und Qualitätsverbesserung. Es hat sich gezeigt, dass maschinelles Lernen (ML) in diesen Bereichen zunehmend effektive Lösungen bietet, was durch die wachsenden Fähigkeiten von Hardware, Cloud-basierten Lösungen und neu eingeführten, hochmodernen Algorithmen erleichtert wird. Gleichzeitig wird das efﬁcient Management von Wartungsaktivitäten immer wichtiger, um die Kosten im Zusammenhang mit Ausfallzeiten und fehlerhaften Produkten zu senken, insbesondere in wettbewerbsintensiven fortgeschrittenen Fertigungsindustrien wie der Halbleiterherstellung[7].
Die vorausschauende Instandhaltung wird auf der Grundlage einer Schätzung des Zustands eines Equipments durchgeführt. PdM-Systeme ermöglichen die frühzeitige Erkennung anstehender Ausfälle und ermöglichen rechtzeitige Vorab-Interventionen dank Vorhersage-Tools, die auf historischen Daten basieren, ad hoc deﬁned Gesundheitsfaktoren, statistische Inferenz Methoden und technische Ansätze. Unter den statistischen, auf Inferenz basierenden Methoden sind diejenigen, die auf ML basieren, am besten geeignet, um mit der Modellierung hoch-dimensionaler Probleme umzugehen.
Der Erfolg von Modellen zur vorausschauenden Instandhaltung hängt von drei Hauptkomponenten ab[8]:
* Die richtigen Daten zur Verfügung zu haben.
* Das Problem richtig einrahmen.
* Die Prognosen richtig auswerten.
## DATA-Sammlung
Um ein Ausfallmodell zu erstellen, benötigen wir genügend historische Daten, die es uns ermöglichen, Informationen über Ereignisse zu erfassen, die zu einem Ausfall führen. Darüber hinaus können allgemeine "statische" Merkmale des Systems auch wertvolle Informationen wie mechanische Eigenschaften, durchschnittliche Nutzung und Betriebsbedingungen liefern. Allerdings sind nicht immer mehr Daten besser. Bei der Datenerfassung zur Unterstützung eines Ausfallmodells ist es wichtig, eine Inventur wie folgt durchzuführen[8]:
Welche Arten von Fehlern können auftreten? Welche werden wir versuchen vorherzusagen?
Wie sieht der "Fehlerprozess" aus? Ist es ein langsamer oder ein akuter Abbauprozess?
Welche Teile der Maschine/System könnten mit jeder Art von Fehler verbunden sein? Was kann an jedem von ihnen gemessen werden, das seinen Zustand widerspiegelt? Wie oft und mit welcher Genauigkeit müssen diese Messungen durchgeführt werden?
## Problem Modellierung
Mit all diesen Informationen können wir nun entscheiden, welche Modellierungsstrategie am besten zu den verfügbaren Daten und dem gewünschten Ergebnis passt, oder zumindest, welcher der beste Startkandidat ist. Es gibt mehrere Modellierungsstrategien für die prädiktive Instandhaltung, und wir werden vier von ihnen in Bezug auf die Frage beschreiben, die sie beantworten wollen und welche Art von Daten sie benötigen:
Regressionsmodelle zur Vorhersage der Restnutzungsdauer (RUL)
Klassifizierungsmodelle zur Vorhersage von Fehlern innerhalb eines bestimmten Zeitfensters
Flaggen von anomalem Verhalten
Überlebensmodelle zur Vorhersage der Ausfallwahrscheinlichkeit im Zeitverlauf.
# Machine Learning Verfahren für die prädiktive Wartung
Um eine vorbeugende Wartung durchzuführen, fügen wir zunächst Sensoren zum System hinzu, die Daten über seine Betriebsabläufe überwachen und sammeln. Daten für die vorausschauende Instandhaltung sind Zeitreihendaten. Zu den Daten gehören ein Zeitstempel, eine Reihe von Sensormesswerten, die gleichzeitig mit Zeitstempeln gesammelt werden, und Gerätekennzeichnungen. Ziel der vorausschauenden Instandhaltung ist es, zum Zeitpunkt "t" anhand der Daten bis zu diesem Zeitpunkt vorherzusagen, ob das Gerät in naher Zukunft ausfallen wird[9].
ML-basiertes PdM kann in zwei Hauptklassen unterteilt werden[7]:
**Überwacht:** wo Informationen über das Auftreten von Fehlern im Modellierungsdatensatz vorhanden sind, die auf eine der beiden Arten formuliert werden können:
Klassifikationsansatz - prognostiziert, ob in den nächsten n-Schritten die Möglichkeit eines Ausfalls besteht.
Regressionsansatz - prognostiziert, wie viel Zeit bis zum nächsten Ausfall verbleibt. Wir nennen das Restnutzungsdauer (RUL).
**Unüberwacht:** wenn logistische und/oder prozessuale Informationen verfügbar sind, aber keine wartungsbezogenen Daten vorliegen.
Die Verfügbarkeit von Wartungsinformationen hängt in erster Linie von der Art der bestehenden Instandhaltungsrichtlinie ab.
Aus ML-Sicht erfordern überwachte Ansätze die Verfügbarkeit eines Datensatzes S:
S={xi, yi}n;i-1, wobei ein Paar {xi, yi}(genannt Beobachtung) die Informationen über die i-te Prozessiteration enthält. Hier enthält der Vektor xi∈R1×p Informationen über die p-Variablen, die mit dem verfügbaren Prozess oder der Logistik verbunden sind.
Informationen. Abhängig von der Art der Ausgabe y sind zwei Klassen von überwachten Problemen möglich[7]:
* wenn y kontinuierliche Werte annimmt, ergibt sich ein Regressionsproblem;
* wenn y von kategorischen Werten ausgeht, ergibt sich ein classiﬁcation Problem.
## Algorithmen des maschinellen Lernens für die prädiktive Wartung
Bei PdM-Problemen entstehen regressionsbasierte Formulierungen in der Regel bei der Vorhersage der Restnutzungsdauer eines Prozesses/Ausrüstung, direkt oder indirekt, während classiﬁcation-basierte PdM-Formulierungen auftreten, wenn es darum geht, zwischen gesunden und ungesunden Zuständen des überwachten Systems zu unterscheiden[7].
## Regression:
Regression ist eine der beliebtesten Methoden in der Statistik. Die Regressionsanalyse schätzt die Beziehungen zwischen den Variablen, findet Schlüsselmuster in großen und vielfältigen Datensätzen und wie sie zueinander in Beziehung stehen[10].
### Lineare Regression
In ML haben wir einen Satz von Eingangsvariablen (x), die zum Bestimmen der Ausgangsvariablen (y) verwendet werden. Zwischen den Eingangsgrößen und der Ausgangsgröße besteht eine Beziehung. Das Ziel von ML ist es, diese Beziehung zu quantifizieren.
In der linearen Regression wird die Beziehung zwischen den Eingangsgrößen (x) und der Ausgangsgröße (y) als Gleichung der Form y = a + bx ausgedrückt. Das Ziel der linearen Regression ist es also, die Werte der Koeffizienten a und b herauszufinden. Hier ist a der Schnittpunkt und b die Steigung der Linie[11].

![](https://cdn-images-1.medium.com/max/800/1*LEmBCYAttxS6uI6rEyPLMQ.png)

Das Ziel eines linearen Regressionsmodells ist es, eine Beziehung zwischen einem oder mehreren Merkmalen (unabhängige Variablen) und einer kontinuierlichen Zielvariablen (abhängige Variable) zu finden. Wenn es nur ein Merkmal gibt, wird es Uni-variable lineare Regression genannt und wenn es mehrere Merkmale gibt, wird es Multiple lineare Regression genannt.
### Polynomielle Regression
Es wird weiterhin als lineares Modell betrachtet, da die den Merkmalen zugeordneten Koeffizienten/Gewichte weiterhin linear sind. x² ist nur ein Merkmal. Allerdings ist die Kurve, die wir anpassen, quadratisch.
Diese Methode wird verwendet, wenn die gerade Linie die Muster in den Daten nicht erfassen kann. Dies ist ein Beispiel für Unterpassung, das durch Berechnung des niedrigen RMSE- und R²-Scores der linearen Linie untersucht werden kann[12]:

![](https://cdn-images-1.medium.com/max/800/1*-j7StdUGMAFvLGx7hD-Nzg.png)

![](https://cdn-images-1.medium.com/max/800/1*dUAJL0vVJw7gfb5cq3eluA.png)

Um die Unteranpassung zu überwinden, müssen wir die Komplexität des Modells erhöhen und eine Gleichung höherer Ordnung erzeugen, indem wir die Kräfte der ursprünglichen Merkmale als neue Merkmale hinzufügen können. Das lineare Modell,

![](https://cdn-images-1.medium.com/max/1600/1*adrhNj5POluyuFCa9WfBIg.png)

kann umgewandelt werden in

![](https://cdn-images-1.medium.com/max/1600/1*rL76rQ1hhrvPjAQFwvpN4w.png)
![](https://cdn-images-1.medium.com/max/1600/1*uJtlIlaT-o3DDh5VaGsy4A.png)

Vor der Implementierung der polynomialen Regression müssen bestimmte Prinzipien beachtet werden[13]:
* Das angepasste Modell ist zuverlässiger, wenn es auf einer großen Anzahl von Beobachtungen basiert.
* Extrapolieren Sie nicht über die Grenzen der beobachteten Werte hinaus.
* Wählen Sie Werte für den Prädiktor (x), die nicht zu groß sind, da sie bei Polynomen höheren Grades zu einem      Überlauf führen; skalieren Sie x gegebenenfalls nach unten.
* Ziehen Sie kein falsches Vertrauen aus niedrigen P-Werten, verwenden Sie diese zur Unterstützung Ihres Modells nur, wenn die Darstellung vernünftig erscheint.
### ARIMA
Ein ARIMA-Modell ist eine Klasse von statistischen Modellen zur Analyse und Prognose von Zeitreihendaten.
Es bietet explizit eine Reihe von Standardstrukturen in Zeitreihendaten und stellt somit eine einfache und dennoch leistungsstarke Methode zur Verfügung, um geschickte Zeitreihendatenprognosen zu erstellen.
ARIMA ist ein Akronym, das für AutoRegressive Integrated Moving Average steht. Es ist eine Verallgemeinerung des einfacheren AutoRegressiven Moving Average und fügt den Begriff der Integration hinzu[14].
Dieses Akronym ist beschreibend und erfasst die wichtigsten Aspekte des Modells selbst. Kurz gesagt, das sind sie:

*AR: Autoregression. Ein Modell, das die abhängige Beziehung zwischen einer Beobachtung und einer Reihe von verzögerten Beobachtungen verwendet.
*I: Integriert. Verwendung der Differenzierung von Rohbeobachtungen (z.B. Subtraktion einer Beobachtung von einer Beobachtung im vorherigen Zeitschritt), um die Zeitreihe stationär zu machen.
*MA: Gleitender Durchschnitt. Ein Modell, das die Abhängigkeit zwischen einer Beobachtung und einem Restfehler von einem gleitenden Durchschnittsmodell verwendet, das auf verzögerte Beobachtungen angewendet wird.

Jede dieser Komponenten wird im Modell explizit als Parameter angegeben. Es wird eine Standardnotation von ARIMA(p,d,q) verwendet, wobei die Parameter durch ganzzahlige Werte ersetzt werden, um schnell das verwendete spezifische ARIMA-Modell anzuzeigen.
Die Parameter des ARIMA-Modells sind wie folgt definiert[14]:

* p: Die Anzahl der im Modell enthaltenen Verzögerungsbeobachtungen, auch Verzögerungsreihenfolge genannt.
* d: Die Anzahl der Male, in denen die Rohbeobachtungen unterschieden werden, wird auch als Grad der Unterscheidung bezeichnet.
* q: Die Größe des Fensters des gleitenden Mittelwerts, auch als Ordnung des gleitenden Mittelwerts bezeichnet.

Es wird ein lineares Regressionsmodell mit der vorgegebenen Anzahl und Art von Begriffen erstellt, und die Daten werden durch eine gewisse Differenzierung aufbereitet, um sie stationär zu machen, d.h. Trend- und Saisonstrukturen zu entfernen, die das Regressionsmodell negativ beeinflussen.
Ein Wert von 0 kann für einen Parameter verwendet werden, was bedeutet, dass dieses Element des Modells nicht verwendet wird. Auf diese Weise kann das ARIMA-Modell konfiguriert werden, um die Funktion eines ARMA-Modells und sogar eines einfachen AR-, I- oder MA-Modells zu erfüllen.

## Klassifikation
Klassifizierungsalgorithmen werden verwendet, wenn die gewünschte Ausgabe ein diskretes Etikett ist. Mit anderen Worten, sie sind hilfreich, wenn die Antwort auf Ihre Frage nach Ihrem Unternehmen unter eine begrenzte Anzahl möglicher Ergebnisse fällt. Viele Anwendungsfälle, wie z.B. das Bestimmen, ob eine E-Mail Spam ist oder nicht, haben nur zwei mögliche Ergebnisse. Dies wird als binäre Klassifizierung bezeichnet[15].
![](https://data-science-blog.com/wp-content/uploads/2017/12/linear-classification-problem.png)[16]

### Logistische Regression
Lineare Regressionsvorhersagen sind kontinuierliche Werte (Niederschlag in cm), logistische Regressionsvorhersagen sind diskrete Werte (ob ein Schüler bestanden/nicht bestanden hat) nach Anwendung einer Transformationsfunktion.

Die logistische Regression eignet sich am besten für die binäre Klassifizierung (Datensätze mit y = 0 oder 1, wobei 1 die Standardklasse bezeichnet. Beispiel: Bei der Vorhersage, ob ein Ereignis eintritt oder nicht, wird das Ereignis als 1 eingestuft, bei der Vorhersage, ob eine Person krank wird oder nicht, werden die kranken Instanzen als 1) bezeichnet. Sie ist nach der darin verwendeten Transformationsfunktion benannt, der Logistikfunktion h(x)= 1/ (1 + ex), die eine S-förmige Kurve ist[17].

Bei der logistischen Regression erfolgt die Ausgabe in Form von Wahrscheinlichkeiten der Standardklasse (im Gegensatz zur linearen Regression, bei der die Ausgabe direkt erzeugt wird). Da es sich um eine Wahrscheinlichkeit handelt, liegt die Ausgabe im Bereich von 0-1. Die Ausgabe (y-Wert) wird durch Protokolltransformation des x-Wertes unter Verwendung der Logistikfunktion h(x)= 1/ (1 + e^ -x) erzeugt. Anschließend wird ein Schwellenwert angewendet, um diese Wahrscheinlichkeit in eine binäre Klassifizierung zu zwingen[17].
![](https://www.dataquest.io/blog/content/images/2018/04/Logistic-Function.png)

In der Abbildung, um zu bestimmen, ob ein Tumor bösartig ist oder nicht, ist die Standardvariable y=1 (Tumor=bösartig) ; die Variable x könnte ein Maß für den Tumor sein, z.B. die Größe des Tumors. Wie in der Abbildung dargestellt, transformiert die Logistikfunktion den x-Wert der verschiedenen Instanzen des Datensatzes in den Bereich von 0 bis 1, überschreitet die Wahrscheinlichkeit die Schwelle von 0,5 (dargestellt durch die horizontale Linie), wird der Tumor als bösartig eingestuft[17].

Die logistische Regressionsgleichung P(x) = e ^ (b0 +b1x) / (1 + e(b0 + b1x)) kann in ln(p(x) / 1-p(x)) = b0 + b1x umgewandelt werden.

Das Ziel der logistischen Regression ist es, aus den Trainingsdaten die Werte der Koeffizienten b0 und b1 so zu ermitteln, dass der Fehler zwischen dem vorhergesagten Ergebnis und dem tatsächlichen Ergebnis minimiert wird. In Abbildung 2, um festzustellen, ob ein Tumor bösartig ist oder nicht, ist die Standardvariable y=1 (Tumor=bösartig); die x-Variable könnte eine Messung des Tumors sein, wie z.B. die Größe des Tumors.  Wie in der Abbildung dargestellt, transformiert die Logistikfunktion den x-Wert der verschiedenen Instanzen des Datensatzes in den Bereich von 0 bis 1, überschreitet die Wahrscheinlichkeit die Schwelle von 0,5 (dargestellt durch die horizontale Linie), wird der Tumor als bösartig eingestuft. 

Die logistische Regressionsgleichung P(x) = e ^ (b0 +b1x) / (1 + e(b0 + b1x)) kann in ln(p(x) / 1-p(x)) = b0 + b1x umgewandelt werden. 

Das Ziel der logistischen Regression ist es, aus den Trainingsdaten die Werte der Koeffizienten b0 und b1 so zu ermitteln, dass der Fehler zwischen dem vorhergesagten Ergebnis und dem tatsächlichen Ergebnis minimiert wird.  Diese Koeffizienten werden mit Hilfe der Technik der Maximum-Likelihood-Schätzung geschätzt.

### K-neuester Nachbar (KNN)
KNN ist die Abkürzung für die K-nearest neighbor-Methode, bei der der Benutzer den Wert von K angibt. Im Gegensatz zu früheren Algorithmen verwendet der k-nearest neighbours-Algorithmus den gesamten Datensatz als Trainingssatz, anstatt den Datensatz in einen Trainingssatz und ein Testset aufzuteilen[18].
Wenn ein Ergebnis für eine neue Dateninstanz benötigt wird, durchläuft der KNN-Algorithmus den gesamten Datensatz, um die k-nächsten Instanzen der neuen Instanz oder die k-Zahl der Instanzen zu finden, die dem neuen Datensatz am ähnlichsten sind, und gibt dann den Mittelwert der Ergebnisse (bei einem Regressionsproblem) oder den Modus (häufigste Klasse) für ein Klassifizierungsproblem aus. Der Wert von k ist benutzerdefiniert.
Das Ziel von KNN ist es, ein Ergebnis für eine neue Dateninstanz vorherzusagen. Der Algorithmus trainiert die Maschine, den gesamten Datensatz zu überprüfen, um die k-nächsten Instanzen zu dieser neuen Dateninstanz zu finden oder um die k-Anzahl der Instanzen zu finden, die der neuen Instanz am ähnlichsten sind. Die Vorhersage, oder Ausgabe, ist eines von zwei Dingen[18]:

- Der Modus oder die häufigste Klasse, in einem Klassifizierungsproblem.
- Der Mittelwert der Ergebnisse in einem Regressionsproblem

Dieser Algorithmus verwendet in der Regel Verfahren zur Bestimmung der Nähe, wie z.B. euklidische Entfernung und Hamming-Distanz.
In K bedeutet Algorithmus, für jeden Testdatenpunkt würden wir die K nächsten Trainingsdatenpunkte betrachten und die am häufigsten vorkommenden Klassen nehmen und diese Klasse den Testdaten zuordnen. Daher stellt K die Anzahl der Trainingsdatenpunkte dar, die in der Nähe des Testdatenpunktes liegen, mit dem wir die Klasse finden werden.
Die Vorteile von KNN sind seine Einfachheit und Benutzerfreundlichkeit. Obwohl es viel Zeit in Anspruch nehmen kann[19]. 

![](https://cdn-images-1.medium.com/max/800/0*uqQXfB9PozBiylY1.gif)

Bei Verwendung einer hohen Anzahl von Eingangsgrößen kann das maschinell erlernte Verständnis von "Nähe" beeinträchtigt werden. Diese Situation, bekannt als der Fluch der Dimensionalität, kann vermieden werden, indem Sie Ihre Eingabevariablen auf diejenigen beschränken, die für die Vorhersage der Ausgabe am wichtigsten sind.
# Fazit
Im Alltag sind wir auf viele Systeme und Maschinen angewiesen. Wir benutzen ein Auto, um zu reisen, ein Lift fährt auf und ab und ein Flugzeug, um zu fliegen. Strom kommt durch Turbinen und in einer Krankenhausmaschine hält uns am Leben. Diese Systeme können ausfallen. Einige Misserfolge sind nur eine Unannehmlichkeit, während andere Leben oder Tod bedeuten könnten. Wenn die Einsätze hoch sind, führen wir regelmäßige Wartungsarbeiten an unseren Systemen durch. So werden beispielsweise Autos alle paar Monate und Flugzeuge täglich gewartet. Wie wir jedoch später in diesem Artikel ausführlich besprechen werden, führen diese Ansätze zu Ressourcenverschwendung.
Vorausschauende Wartung vermeidet sowohl die Extreme als auch die maximale Nutzung der Ressourcen. Vorausschauende Wartung erkennt die Anomalien und Ausfallmuster und liefert Frühwarnungen. Diese Warnungen können eine effiziente Wartung dieser Komponenten ermöglichen.



## Quellen:
[1]https://www.computerwoche.de/a/machine-learning-darum-geht-s,3330413
[2]https://www.it-zoom.de/it-director/e/wie-funktioniert-eigentlich-machine-learning-15888/
[3]https://data-science-blog.com/blog/2017/06/06/was-ist-eigentlich-machine-learning-artikelserie/
[4]https://data-science-blog.com/blog/2017/07/02/uberwachtes-vs-unuberwachtes-maschinelles-lernen/
[5]https://mapr.com/blog/predictive-maintenance-success-with-ai-ml/
[6]https://www.itwm.fraunhofer.de/de/abteilungen/sys/maschinenmonitoring-und-regelung/predictive-maintenance-instandhaltung-machinelearning.html
[7]https://www.researchgate.net/publication/277723565_Machine_Learning_for_Predictive_Maintenance_A_Multiple_Classifier_Approach
[8]https://medium.com/bigdatarepublic/machine-learning-for-predictive-maintenance-where-to-start-5f3b7586acfb
[9]https://www.infoq.com/articles/machine-learning-techniques-predictive-maintenance
[10]https://www.sas.com/en_ie/insights/articles/analytics/a-guide-to-predictive-analytics-and-machine-learning.html
[11]https://towardsdatascience.com/linear-regression-using-python-b136c91bf0a2
[12]https://towardsdatascience.com/polynomial-regression-bbe8b9d97491
[13]https://www.statsdirect.com/help/regression_and_correlation/polynomial.htm
[14]https://machinelearningmastery.com/arima-for-time-series-forecasting-with-python/
[15]https://www.datascience.com/blog/regression-and-classification-machine-learning-algorithms
[16]https://data-science-blog.com/blog/2017/12/20/maschinelles-lernen-klassifikation-vs-regression/
[17]https://www.dataquest.io/blog/top-10-machine-learning-algorithms-for-beginners/
[18]https://www.bmc.com/blogs/machine-learning-algorithms/
[19]https://towardsdatascience.com/k-nearest-neighbours-introduction-to-machine-learning-algorithms-18e7ce3d802a
[20]https://www.datascience.com/blog/regression-and-classification-machine-learning-algorithms
