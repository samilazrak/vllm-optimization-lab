# Interprétation

*[English version](findings.md)*

Ce document sépare volontairement trois choses : ce que cette campagne mesure, ce
que le livre mesure, et ce qui n'est pas reproduit du tout.

Toutes les mesures citées viennent de [`results/summary.csv`](../results/summary.csv)
et des logs de [`results/raw/`](../results/raw/), produits sur un L40S 46 Go avec
vLLM 0.29.0.

## 1. Le profil mémoire se reproduit à moins de 1 %

| Mesure | Ce dépôt | Livre | Écart |
|---|---|---|---|
| Poids `base` | 27,52 GiB | 27,5185 GiB | identique |
| KV cache `base` | 11,06 GiB | 11,00 GiB | +0,5 % |
| Tokens cachables `base` | 72 496 | 72 064 | +0,6 % |
| Concurrence max `base` | 1,77× | 1,76× | +0,6 % |
| Poids `awq` | 9,44 GiB | 9,36 GiB | +0,9 % |
| KV cache `awq` | 29,09 GiB | 29,15 GiB | -0,2 % |
| Tokens cachables `awq` | 190 672 | 191 056 | -0,2 % |

La version de vLLM utilisée ici est nettement postérieure à celle du livre, et
pourtant rien ne bouge. La raison est mécanique : ces nombres sont une
soustraction entre la capacité de la carte et la taille du modèle. Le serveur
n'intervient que sur la marge qu'il se réserve pour les activations et les graphes
CUDA, et cette marge a très peu changé entre les deux versions.

C'est une bonne nouvelle méthodologique : **le profil mémoire est le point le plus
stable et le plus transposable du chapitre.** Il se calcule à l'avance et se
vérifie en lisant quatre lignes de log, sans lancer un seul benchmark.

Côté service, la reproduction est bonne sur le débit (+1 % sur les deux runs
`base`, +4 % sur `awq__sharegpt`) et sur l'ITL (42,4 ms contre 43,2 sur
`base__sharegpt`), ce qui situe l'exécution du modèle au même niveau.

**Une seule métrique diverge franchement : le TTFT.**

| Run | Ce dépôt | Livre | Écart |
|---|---|---|---|
| `base__sharegpt` | 145,2 ms | 104,2 ms | +39 % |
| `awq__sharegpt` | 75,6 ms | 59,3 ms | +27 % |

L'écart est trop large pour être ignoré et trop isolé pour être attribué au GPU :
si le calcul était plus lent, l'ITL et le débit le montreraient aussi. Il pointe
vers le chemin d'admission d'une requête, le tokenizer ou l'hôte plutôt que vers
le décodage. Cette partie n'a pas été instrumentée pendant la campagne, donc la
cause reste inconnue. Elle est consignée ici comme un écart non résolu, pas comme
un détail.

## 2. Le gain AWQ est réel, son explication ne l'est pas

Le livre pose la chaîne causale suivante : les poids 4 bits libèrent de la VRAM,
la VRAM libérée va au KV cache, un cache plus grand permet des batches plus gros
et moins d'évictions, donc le débit monte. Les deux premiers maillons sont
confirmés par le tableau ci-dessus. **Le troisième ne tient pas dans ces
conditions de mesure.**

Le calcul qui le montre tient en une division. Sur ShareGPT, une requête pèse
429 tokens en moyenne (223 d'entrée, 206 de sortie). Le KV cache de `base`, le
plus petit des trois, en contient 72 496, soit de la place pour **169 requêtes
simultanées**. Le benchmark en lance 10. Le cache est utilisé à 6 % de sa
capacité utile, et sur Prefix Repetition à 9 %.

Autrement dit, `base` et `awq` tenaient toutes les deux les 10 requêtes en vol
sans la moindre pression mémoire. Le batching ne peut donc pas expliquer l'écart
de débit. Ce qui l'explique :

| | `base` | `awq` | rapport |
|---|---|---|---|
| Poids du modèle | 27,52 GiB | 9,44 GiB | **2,92×** |
| ITL moyen | 42,4 ms | 15,2 ms | **2,79×** |
| Output TPS (ShareGPT) | 230,8 | 640,1 | **2,77×** |
| Durée du run | 1 783 s | 643 s | **2,77×** |

À faible batch, le décodage est borné par la bande passante mémoire : à chaque
token généré, le GPU relit l'intégralité des poids. Diviser les poids par 2,92
divise donc le temps par token par un facteur voisin, et c'est exactement ce
qu'on observe (2,79). Les trois autres rapports suivent à 2,77, ce qui est la
signature d'un système où **une seule grandeur a changé**.

La nuance importe, parce qu'elle change la prédiction qu'on tire de la mesure.
Si le gain venait du batching, il grandirait avec la concurrence. S'il vient de
la bande passante des poids, il est déjà là à une requête et **s'érode** quand le
batch grossit, puisque le coût de lecture des poids s'amortit alors sur plusieurs
séquences.

Ce n'est pas une erreur du livre : l'expansion du cache de 1,77× à 4,66× de
concurrence soutenable est bien réelle, et c'est elle qui compte sur une charge
saturée ou à contextes longs. C'est le protocole de mesure qui ne l'atteint pas,
en plafonnant la concurrence à 10. La conclusion correcte est plus étroite que
celle affichée : **sur cette charge, AWQ accélère le décodage ; le bénéfice
mémoire reste en réserve.**

Pour le tester il faudrait relancer la matrice avec `--max-concurrency` bien
au-delà de 170 sur ShareGPT, et regarder si le rapport `awq` / `base` s'écrase ou
tient. C'est ce qu'a fait le test de charge du point 6 : le rapport s'écrase
(de 2,82 à 1,30) et ne remonte pas.

## 3. Le réglage manuel n'a aucun effet mesurable

| Run | `awq` | `tuned` | Écart |
|---|---|---|---|
| ShareGPT | 1 334,2 TPS | 1 335,3 TPS | +0,08 % |
| Prefix Repetition | 2 873,0 TPS | 2 867,1 TPS | -0,2 % |

`tuned` ajoute pourtant six flags : `--gpu-memory-utilization 0.95`,
`--enable-prefix-caching`, `--enable-chunked-prefill`, `--max-num-seqs 512`,
`--max-num-batched-tokens 8192` et `--block-size 16`. Deux causes se cumulent
pour annuler leur effet.

**Le prefix caching et le chunked prefill sont activés par défaut depuis vLLM
0.29.** Les demander explicitement ne change rien : `base` en bénéficiait déjà,
ce que le taux de réutilisation du point 4 confirme directement. Le livre les
présente comme des optimisations à activer ; ce sont désormais des valeurs par
défaut, et une part du gain que le chapitre attribue au réglage est déjà dans la
baseline.

**Le seul gain réel est de 0,94 GiB de KV cache** (29,09 à 30,03 GiB), obtenu en
poussant `--gpu-memory-utilization` de 0,90 à 0,95. Il porte sur la ressource dont
le point 2 montre qu'elle n'était pas contraignante. Élargir une réserve déjà
utilisée à 6 % ne produit rien.

Le résultat est négatif, et c'est le plus utile du lot : il rappelle qu'un flag
n'améliore une charge que s'il desserre la contrainte qui la limite, et qu'il faut
donc avoir identifié cette contrainte avant de régler quoi que ce soit.

## 4. Le prefix caching a fonctionné sans se voir

Le serveur journalise un taux de réutilisation cumulé. Sur le run `base`, qui
enchaîne ShareGPT puis Prefix Repetition sans redémarrage :

| Moment | Taux cumulé |
|---|---|
| Fin de la phase ShareGPT | 0,2 % |
| Fin de la phase Prefix Repetition | 49,5 % |

Les deux phases totalisent 958 647 tokens d'entrée, dont 512 028 pour la phase
prefix. Comme la phase ShareGPT n'apporte quasiment aucun hit, les 49,5 % cumulés
se concentrent sur la seconde, ce qui la situe **autour de 90 % de réutilisation**.
Le mécanisme a donc parfaitement opéré, et l'écart 0,2 % contre 90 % est une
bonne illustration de ce que le choix du dataset décide : du trafic
conversationnel réel ne partage presque rien, du synthétique à 10 préfixes
partage presque tout.

Et pourtant le TTFT ne bouge pas : 150 ms sur `base__prefix` avec 512 tokens
d'entrée, contre 145 ms sur `base__sharegpt` avec 223 tokens. Servir deux fois
plus de prompt au même prix est bien le signe du cache, mais le gain absolu est
noyé. Le prefill pèse 145 ms quand le décodage d'une réponse en pèse environ
8 600.

**Le prefix caching se paie en TTFT, et cette campagne mesure du débit.** Sur une
charge interactive à réponses courtes, la hiérarchie s'inverserait.

## 5. Le serving distribué (non reproduit)

Cette section rapporte les résultats du livre. **Aucune mesure de ce dépôt ne les
confirme ni ne les infirme** : l'étape 8 demande deux pods multi-GPU aux
interconnexions différentes, ce qui sort du budget de cette campagne. Les configs
`tp2` et `tp4` existent dans `scripts/01-serve.sh` pour qui a le matériel.

**Résultat A : le multi-GPU peut être pire que le mono-GPU.**

| Instance | GPU | Interconnexion | Gagnant |
|---|---|---|---|
| g6e.12xlarge | 4× L40S | PCIe, pas de NVLink | **le mono-GPU** |
| p4d.24xlarge | 8× A100 | NVLink | le 4-GPU |

Le L40S est pourtant meilleur que l'A100 en inférence mono-GPU. C'est
l'interconnexion qui décide : sans NVLink, l'overhead de synchronisation du
tensor parallelism annule le gain de parallélisme.

**Résultat B : même quand le distribué gagne, quatre instances indépendantes le
battent en throughput** : 9 816 contre 3 926 TPS sur p4d.

D'où la conclusion : **le bénéfice du distribué n'est pas le débit, c'est la
latence et la taille de modèle accessible.** Sur p4d, passer de 1 à 4 GPU fait
tomber le TTFT de 66 à 33 ms. Ce gain-là, le scaling horizontal ne l'atteint
jamais : ajouter des répliques n'améliore pas la latence d'une requête.

## 6. Sous charge : le gain AWQ fond, et la mémoire libérée ne sert pas au débit

Test de charge du 19 décembre 2026, qui fait suite au point 2 : même GPU (L40S
46 Go, un autre pod RunPod), même vLLM 0.29.0, configs `base`, `awq` et `tuned`
inchangées. Protocole : ShareGPT seul, débit de requêtes illimité,
`--max-concurrency` à 10, 64, 170, 256, 350 et 512, et 4 × N prompts (500 au
minimum). Prefix Repetition est écarté : le partage des préfixes dans le cache
brouillerait le point de saturation qu'on cherche. Les données sont dans
[`results/load-sweep/`](../results/load-sweep/), et le tableau complet, avec les
colonnes vues par le serveur (requêtes en cours et en attente, remplissage du KV
cache, préemptions), dans
[`results/load-sweep/report.md`](../results/load-sweep/report.md).

### La prédiction, écrite avant le run

- `base` sature vers 169 requêtes simultanées (72 496 tokens / 429 par requête),
  `awq` vers 444, `tuned` vers 459.
- Une fois le cache plein : le débit plafonne, le TTFT explose, l'ITL reste
  stable.
- `tuned` dépasse `awq` d'environ 3 % (son cache est 3 % plus grand), et son
  `--max-num-seqs 512` peut l'aider entre 256 et 350.
- Si le point 2 est juste, le rapport `awq` / `base` baisse quand la charge
  monte, puis remonte une fois le cache de `base` saturé : une courbe en U.

### Ce qui a été mesuré

| Concurrence | `base` (tok/s) | `awq` (tok/s) | `tuned` (tok/s) | `awq` / `base` | TTFT `awq` | TTFT `tuned` |
|---|---|---|---|---|---|---|
| 10 | 440 | 1 243 | 1 245 | **2,82** | 74 ms | 75 ms |
| 64 | 1 847 | 3 628 | 3 826 | 1,96 | 280 ms | 281 ms |
| 170 | 2 902 | 4 278 | 4 504 | 1,47 | 0,85 s | 0,85 s |
| 256 | 3 294 | 4 318 | 4 310 | 1,31 | 1,5 s | 1,5 s |
| 350 | 2 950 | 4 007 | 3 980 | 1,36 | 8,7 s | **2,1 s** |
| 512 | 3 205 | 4 154 | 3 780 | **1,30** | 22,3 s | **3,1 s** |

Débit total en tokens par seconde, TTFT moyen.

![Débit selon la charge](../figures/load-throughput.png)

![TTFT selon la charge](../figures/load-ttft.png)

![ITL selon la charge](../figures/load-itl.png)

### Ce que ça montre

**Il n'y a pas de courbe en U.** Le rapport `awq` / `base` passe de 2,82 à
environ 1,3 et ne remonte pas. Les trois configs plafonnent entre 170 et 256
requêtes : vers 3 000 à 3 300 tokens/s pour `base`, vers 4 000 à 4 300 pour
`awq` et `tuned`.

**À saturation, la taille des poids ne compte plus.** À 256 requêtes en cours,
les trois configs ont la même ITL, environ 102 ms, alors que les poids de `base`
sont 2,9× plus lourds. Le calcul théorique ci-dessous dit pourquoi.

### Le calcul théorique d'une étape de décodage

À chaque étape, le GPU produit un token pour chaque requête en cours. Il a pour
cela deux tâches : lire en mémoire les poids et le KV cache, et faire les
multiplications de matrices. Les deux durées s'estiment à partir de la fiche du
L40S (864 Go/s de bande passante, 362 TFLOPS en FP16 sans sparsité) :

- **lecture** : les poids (27,52 ou 9,44 GiB) plus le KV cache occupé, à 160 Ko
  par token. Cette valeur sort des logs (11,06 GiB pour 72 496 tokens) et colle
  à la théorie : 40 couches × 8 têtes KV × 128 dimensions × 2 (K et V) ×
  2 octets ;
- **calcul** : environ 28 GFLOP par token traité (2 × 14 milliards de
  paramètres utilisés), pour les requêtes en décodage plus les tokens de prompt
  intercalés, déduits du débit d'entrée mesuré.

**À 10 requêtes** (1 bloc ≈ 2 ms) :

```
          lire                 calculer   mesuré
base   █████████████████ 35   ▏ 2         █████████████████████ 42
awq    ██████ 12              ▏ 2         ███████ 15
```

Le compte colle. La lecture explique 82 à 83 % du temps mesuré pour les deux
configs, et le calcul est négligeable. C'est une confirmation indépendante du
point 2 : AWQ lit 3× moins, donc il va presque 3× plus vite.

**À 256 requêtes** (1 bloc ≈ 4 ms) :

```
          lire          calculer (100 %)   mesuré
base   ████████████ 48   ████████ 33       ██████████████████████████ 103
awq    ███████ 29        █████████ 38      █████████████████████████ 102
                                           └── ~55-65 ms que rien n'explique ──┘
```

Le compte ne colle plus. Même en additionnant lecture et calcul, `awq`
n'atteint que 67 ms sur 102. Deux choses restent sûres :

- **la lecture ne limite plus** : si elle limitait, `awq` (29 ms) serait bien
  plus rapide que `base` (48 ms), alors que leurs temps mesurés sont égaux ;
- **le calcul est le même pour les deux configs**, puisqu'AWQ ne stocke que les
  poids en 4 bits et calcule en 16 bits. C'est le candidat le plus probable,
  mais il n'explique les 102 ms que si le GPU tourne à environ 35 % de sa
  puissance théorique.

Le reste peut venir de kernels moins efficaces à gros batch (dont les kernels
4 bits), de l'attention, ou du CPU (16 vCPU) qui ordonnance 256 requêtes à
chaque étape. Seul un profilage d'une étape de décodage peut trancher.

**La bascule explique pourquoi l'avantage d'AWQ fond si vite.** Le calcul pèse
plus lourd que la lecture des poids à partir de 50 à 150 tokens par étape pour
`awq`, mais seulement à partir de 155 à 440 pour `base` (selon que le GPU tourne
à 35 % ou à 100 % de sa puissance) :

```
requêtes →     10        64          170         256
awq      :  [lire ][------------- calculer + ? ----------]
base     :  [---------- lire ---------][--- calculer + ? ---]
```

`awq` a peu à lire, donc le calcul le rattrape tôt. `base` reste plus longtemps
limité par la lecture. Entre les deux, `awq` est déjà au plafond pendant que
`base` gagne encore en débit, et l'écart se resserre de 2,8 à 1,3.

Ces chiffres sont des ordres de grandeur : les pics constructeur ne sont jamais
atteints, et les longueurs de contexte sont des moyennes.

### Les autres constats

**`base` est la seule config qui sature sa mémoire.** Son KV cache monte à 89 %
à 170 requêtes, puis reste à 100 % à partir de 256, avec 241, 416 et 597
préemptions à 256, 350 et 512. La saturation arrive entre 170 et 256 plutôt
qu'à 169, parce qu'une requête en cours n'occupe pas encore ses 429 tokens.

**`awq` ne remplit jamais plus de 51 % de son cache.** La valeur par défaut de
`--max-num-seqs` (256 dans cette version) plafonne le nombre de requêtes en
cours : le log serveur n'en montre jamais plus de 256. Au-delà, les requêtes
attendent leur tour, d'où un TTFT de 8,7 s à 350 et de 22 s à 512, avec la
moitié du cache vide. La mémoire libérée par AWQ reste inutilisée avec les
réglages par défaut.

**`tuned` lève ce plafond, et échange de l'attente contre de la lenteur.** Avec
`--max-num-seqs 512`, il traite jusqu'à 509 requêtes à la fois et remplit son
cache à 95 %. Son débit ne monte pas : +5 % à 64 et 170, autour de 0 à 256 et 350, -9 % à 512, sur un seul run par point.
À 512, le TTFT tombe de 22,3 à 3,1 s, mais l'ITL double, de 113 à 229 ms. Sur une
réponse moyenne de 206 tokens, la durée totale ne baisse pas : environ 46 s pour
`awq` contre environ 50 s pour `tuned`. C'est un bon compromis pour un usage
interactif, où le premier token compte, pas pour du traitement en lot.

### Verdict

1. À 10 requêtes, AWQ donne ×2,8 de débit grâce à la lecture des poids (2,9× plus
   légers, ITL de 42 à 15 ms), avec un KV cache presque vide.
2. Dès 170 à 256 requêtes, le débit plafonne pour les trois configs (environ
   3 000 tokens/s pour `base`, 4 200 pour `awq` et `tuned`) et l'avantage d'AWQ
   tombe à ×1,3. À 256 requêtes en cours, les trois ont la même ITL : la taille
   des poids ne compte plus.
3. `base` est la seule config qui sature sa mémoire (100 %, jusqu'à 597
   préemptions à 512). `awq` ne dépasse pas 51 % de son cache, bridé par la
   valeur par défaut `--max-num-seqs` = 256.
4. `tuned` (`--max-num-seqs 512`) n'augmente pas le débit : à 512, il échange un
   TTFT de 22 s contre 3 s, au prix d'une ITL doublée (113 à 229 ms), sans gain
   sur la durée totale d'une réponse.
5. AWQ accélère d'abord en allégeant la lecture des poids. La mémoire qu'il
   libère ne profite pas au débit sur ce GPU et cette charge, et ne sert la
   latence que si l'on relève `--max-num-seqs`.

### La prédiction face aux mesures

| Prédiction | Mesure |
|---|---|
| `base` sature vers 169 | juste, entre 170 et 256 |
| `awq` et `tuned` saturent vers 444 et 459 | le débit plafonne bien avant, dès 170, pour une raison qui n'est pas la mémoire ; pour `awq`, la vraie limite est `--max-num-seqs` |
| Le débit plafonne, le TTFT explose | juste pour `base` et `awq` ; `tuned` contient son TTFT (3,1 s à 512) |
| L'ITL reste stable une fois saturé | juste tant que le batch cesse de grossir ; elle monte avant, et continue de monter pour `tuned` |
| `tuned` dépasse `awq` d'environ 3 % | faux en débit ; l'intuition sur `--max-num-seqs` était juste, mais l'effet porte sur la latence |
| Courbe en U du rapport `awq` / `base` | réfutée |

### Les limites de ce test

- **Un seul run par point.** Les écarts de quelques pourcents (`tuned` contre
  `awq` à 64 et 170, par exemple) ne se distinguent pas du bruit.
- **Le pod n'est pas celui du point 2** : 16 vCPU contre 32. Le débit et l'ITL
  dépendent du GPU, mais le TTFT dépend aussi du CPU (tokenisation,
  ordonnancement). Le point à 10 requêtes suit aussi un autre protocole (débit
  illimité, 500 prompts, contre 10 requêtes par seconde et 2 000 prompts) : il
  n'est pas directement comparable au run du point 2, même si les débits sont
  proches (1 243 contre 1 334 tokens/s pour `awq`).
- **Les colonnes vues par le serveur sont échantillonnées toutes les 10 s.** Les
  maxima de requêtes en cours, en attente et de remplissage du cache sont donc
  approchés.
- **ShareGPT seul.** Sur des contextes longs, le cache sature bien plus tôt, et
  la mémoire libérée par AWQ pourrait cette fois compter pour le débit.
- **Le goulot à saturation n'est identifié que par élimination** : la lecture
  des poids est exclue, le calcul est le candidat le plus probable, mais les
  chiffres ne collent que si le GPU tourne à environ 35 % de sa puissance
  théorique. Ce qui consomme le reste demande un profilage.

## Ce que le lab ne mesure pas

- **Le KV cache sous pression sur des contextes longs.** La campagne d'origine
  plafonnait la concurrence à 10 (cache à 6 %). Le test de charge du point 6 a
  depuis saturé le cache de `base` sur ShareGPT, mais pas sur des contextes
  longs, où la mémoire libérée par AWQ pourrait compter pour le débit.
- **La dégradation du modèle quantifié.** Le harnais mesure le débit, pas la
  qualité des sorties en 4 bits. Un ×2,77 de throughput ne dit rien du coût en
  précision, et l'arbitrage mémoire contre qualité est le deuxième des cinq
  arbitrages du chapitre.
- **Les techniques ciblées de l'étape 7.** LMCache pour les charges
  prefill-heavy et le speculative decoding pour les charges decode-heavy
  demandent chacun leur propre protocole, avec un dataset qui penche franchement
  d'un côté. La config `tuned` ne couvre que les leviers généraux de cache et de
  batching.
- **La variance entre runs.** Chaque point est un run unique. Les écarts de
  l'ordre du pourcent cités ici, notamment les +1 % et +4 % contre le livre, ne
  sont pas distinguables du bruit sans répétition.

## Le principe directeur

> In practice, we spend most of our effort identifying which optimization
> techniques to apply rather than chasing the perfect configuration.

Cette campagne en donne une illustration involontaire. Les deux résultats les plus
instructifs sont un résultat négatif (le réglage `tuned` n'apporte rien) et une
explication qui s'effondre à la vérification (le gain AWQ ne vient pas du
batching). Dans les deux cas, ce qui manquait n'était pas un flag mais
l'identification de la contrainte qui limitait réellement la charge.

L'ordre de travail qui en découle : comprendre le scénario, se donner un dataset
et des métriques représentatifs, appliquer les optimisations générales pour avoir
une baseline solide, et seulement ensuite cibler la charge. Une configuration
surajustée à un GPU et à un pattern de trafic n'est pas portable, et peut être
mauvaise ailleurs.
