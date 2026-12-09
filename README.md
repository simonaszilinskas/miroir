# MIROIR

**Une recherche par l'image dans [POP](https://pop.culture.gouv.fr/), la plateforme ouverte du patrimoine.** On prend une photo d'un monument ou d'une œuvre, et le site retrouve sa notice dans POP en quelques secondes, avec des modèles ouverts.

Sur 680 photos de test, cherchées parmi 147 000 images, la bonne notice arrive dans les 10 premières réponses :

- **97 %** des fois pour un bâtiment photographié au téléphone, avec la position du téléphone (Google Lens s'en sert aussi) ;
- **94 %** pour une œuvre de musée photographiée (surtout des objets romains d'un seul musée, souvent versés sur Commons par le musée lui-même ou par quelques habitués) ;
- **89 %** pour un vieux tirage sur carton, dont le site lit la légende (réglage choisi sur ces mêmes photos) ;
- **78 %** (dans les 5 premières) pour une œuvre repérée sur une photo de salle du Jeu de Paume (ordre des contours choisi sur ces mêmes photos).

Ces chiffres sont ceux de la moitié « réglage » des photos de test : les réglages ont été choisis dessus, ils sont donc optimistes. L'autre moitié, scellée, sera mesurée une seule fois, après l'indexation de tout POP.

Pour l'instant, un grand point faible : sans la position du téléphone, un bâtiment n'est dans les 10 premières réponses qu'une fois sur trois (37 % ; 43 % dans les 50 premières). Ces mesures portent sur 5 % de POP (101 000 notices sur 2,1 millions). Depuis le 3 novembre, tout POP est indexé et le site y cherche ; la prochaine étape est de le tester avec de vrais visiteurs.

![La recherche de MIROIR sur ordinateur et sur téléphone](docs/images/miroir-1-accueil.jpg)

*La recherche, capture du 13 octobre 2026. Depuis le 3 novembre, la page d'accueil est la recherche elle-même, avec un choix « Rapide » ou « Approfondi ».*

## Sommaire

- [Le besoin](#le-besoin)
- [Ce que fait le prototype](#ce-que-fait-le-prototype)
- [Résultats mesurés](#résultats-mesurés)
- [Comment ça marche](#comment-ça-marche)
- [Ce que j'ai essayé](#ce-que-jai-essayé)
- [Passer à tout POP](#passer-à-tout-pop)
- [Limites et risques](#limites-et-risques)
- [Prochaines étapes](#prochaines-étapes)
- [Annexe : ce que d'autres ont fait](#annexe--ce-que-dautres-ont-fait)
- [Lancer, tester, déployer](#lancer-tester-déployer)
- [Utiliser MIROIR depuis ChatGPT ou Claude](#utiliser-miroir-depuis-chatgpt-ou-claude)
- [Documentation technique](#documentation-technique)

## Le besoin

- POP compte 2,1 millions de notices avec au moins une image.
- On n'y cherche qu'avec des mots : nom, lieu, auteur, référence.
- Un visiteur, un agent ou un chercheur a souvent une image, sans le nom ni la référence.
- POP ne propose pas de recherche à partir d'une image.
- MIROIR fait cette recherche : une photo ou quelques mots en entrée, les notices POP les plus proches en sortie, avec leur lien.

## Ce que fait le prototype

Un premier prototype tourne sur une machine Scaleway allumée pour les démonstrations : **<https://51-159-130-27.sslip.io>**. Mot de passe : demandez-le au porteur du projet. La machine s'allume avec `uv run miroir demo up --type POP2-HM-8C-64G` (durée pas encore mesurée sur ce type de machine) et s'éteint seule après une heure sans visiteur ; le détail est dans [docs/prototype.md](docs/prototype.md), section Hosting. Elle cherche dans tout POP : 2,1 millions de notices avec image. Une recherche par photo prend environ 7 secondes.

La page d'accueil est la recherche : une photo, quelques mots ou les deux, des filtres, et un choix entre deux façons de chercher. Des photos d'œuvres de POP flottent autour du titre.

- **Rapide** : la liste des notices les plus proches en quelques secondes. Elle couvre les quatre cas ci-dessous.
- **Approfondi** (expérimental) : un modèle ouvert, Mistral Large 4, mène la recherche avec les mêmes outils, regarde les images, pose une question au visiteur si besoin et explique chaque notice retenue. Une recherche prend environ une minute. La photo du visiteur part chez Mistral ou OpenRouter, qui servent ce modèle ; la page le dit. Les dépenses sont plafonnées par conversation et par jour. Après une recherche rapide, « Aller plus loin » lance la recherche approfondie.

Dans la recherche rapide :

1. **Photo d'un bâtiment.** Le site devine qu'il s'agit d'un bâtiment et cherche parmi les photos de POP et 10 221 photos de Wikimedia Commons rattachées à 2 726 monuments. Pourquoi Commons : les photos de POP sont souvent anciennes, en noir et blanc, prises sous un seul angle ; celles de Commons, sous licence libre, sont récentes, en couleur et prises de partout, comme celles d'un visiteur. Elles ont fait passer les bâtiments trouvés sans position de 27 % à 37 %. Elles servent seulement de repère : le visiteur ne voit que des notices et des images de POP. Si la photo porte sa position, ou si le visiteur active « Utiliser ma position », les monuments proches passent en tête. La position sert à cette recherche seulement et n'est pas gardée.
2. **Photo d'une salle de musée.** Le site entoure jusqu'à 20 œuvres, les plus grandes et les plus centrales d'abord. Le visiteur touche celle qui l'intéresse.
3. **Vieux tirage sur carton.** Le site repère le carton, lit la légende manuscrite (par exemple « Beaune (Côte-d'Or), église Notre-Dame ») et s'en sert pour chercher. Le visiteur peut corriger ou retirer la légende.
4. **Recherche par mots**, en français ou dans une autre langue : « Pont du Gard », « nature morte au lièvre ».

Les résultats sont classés par ressemblance, du plus proche au plus lointain. Depuis le 4 novembre, la page n'affiche plus de niveau ; le connecteur pour ChatGPT ou Claude donne encore « Très proche », « Proche » ou « Ressemblance ». Sur les photos de test, un résultat « Très proche » est la bonne notice environ 8 fois sur 10 : c'est l'objectif à partir duquel les seuils ont été fixés, sur ces mêmes photos ; il reste à le vérifier sur la moitié scellée. Des filtres (collection, région, département, domaine, période) restreignent la recherche.

Captures du site en ligne, sur ordinateur et sur téléphone :

![Photo d'une salle du Jeu de Paume avec 16 œuvres entourées](docs/images/miroir-2-salle.jpg)

*Photo d'une salle du Jeu de Paume, vers 1942 : le site entoure 16 œuvres ; on touche celle qu'on cherche.*

![Résultat : la tapisserie Vénus, Minerve et Junon](docs/images/miroir-3-oeuvre.jpg)

*Après avoir touché la tapisserie n° 3 : la notice Rose Valland arrive en tête, avec son lien vers POP.*

![Résultat pour une photo de la porte Saint-Julien à La Ferté-Bernard](docs/images/miroir-4-monument.jpg)

*Photo d'un monument prise par un visiteur (trouvée sur Wikimedia Commons) : le site retrouve la porte Saint-Julien à La Ferté-Bernard.*

![Recherche par mots : nature morte au lièvre](docs/images/miroir-5-mots.jpg)

*Recherche par mots, « nature morte au lièvre » : les natures mortes au lièvre arrivent en tête.*

## Résultats mesurés

| Usage | Photos testées | Bonne notice trouvée |
| --- | --- | --- |
| Bâtiment au téléphone, avec position | 152 | 97 % dans les 10 premiers |
| Vieux tirage d'un bâtiment, sur carton | 138 | 89 % dans les 10 premiers |
| Œuvre dans une photo de salle de musée | 99 | 78 % dans les 5 premiers |
| Œuvre de musée photographiée par un visiteur | 291 | 94 % dans les 10 premiers |
| Bâtiment au téléphone, sans position | 516 | 37 % dans les 10 premiers |
| Objet vu sous un autre angle | Joconde | 43 % dans les 10 premiers |
| Description en mots | 500 | 18 % dans les 10 premiers |

### Où arrive la bonne notice

Quand la bonne notice est trouvée, elle est le plus souvent en tête : pour une œuvre de musée photographiée par un visiteur, 82 % des fois en première place.

| Usage | 1re place | 3 premières | 10 premières | 50 premières |
| --- | --- | --- | --- | --- |
| Œuvre de musée photographiée par un visiteur | 82 % | 89 % | 94 % | 96 % |
| Bâtiment au téléphone, avec position | 80 % | 89 % | 97 % | 99 % |
| Vieux tirage sur carton, légende lue | 71 % | 82 % | 89 % | 94 % |
| Œuvre dans une photo de salle (20 contours) | 64 % | 75 % | 81 % | 83 % |
| Objet vu sous un autre angle | 27 % | 35 % | 43 % | 55 % |
| Bâtiment au téléphone, sans position | 26 % | 33 % | 37 % | 43 % |
| Description en mots | 8 % | 13 % | 18 % | 27 % |

### Trouver la notice exacte, ou découvrir ses voisines

Même quand la notice exacte n'est pas dans les 10 premières réponses, ces réponses ne tombent pas au hasard :

- **Objet vu sous un autre angle.** Dans 94 % des cas manqués, les 10 premières réponses contiennent un objet du même type (médaille, monnaie, assiette…) et, dans 84 %, une œuvre du même auteur. En moyenne, 7 réponses sur 10 sont du même type que l'objet cherché.
- **Vieux tirage sur carton.** Dans 87 % des cas manqués, au moins une réponse est dans le même département. En moyenne, près de 3 réponses sur 10 sont dans la même commune que le bâtiment cherché.
- **Bâtiment au téléphone, sans position.** C'est le cas le plus faible : au moins une réponse dans le même département pour 45 % des cas manqués, dans la même commune pour 15 %.

Je pars du constat que trouver la notice exacte n'est pas le seul usage de MIROIR. C'est le choix de Google Lens ou de Pl@ntNet : plusieurs réponses classées, et la personne choisit. Des tests avec de vrais utilisateurs indiqueraient si ces voisines les intéressent autant que la réponse exacte.

*Chiffres mesurés sur la moitié des photos de test qui sert aux réglages, donc optimistes : la moitié scellée sera mesurée une fois, en fin de projet. Trois lignes (bâtiment avec position, salle, mots) viennent de l'index sans les photos Commons. Ce que mesurent deux lignes : « salle de musée », c'est repérer le contour de l'œuvre puis retrouver sa notice, dont les images sont des découpes de la même photo de salle (pas une œuvre reconnue sur la photo d'un visiteur) ; « œuvre photographiée par un visiteur », ce sont surtout des objets du musée Saint-Raymond à Toulouse, souvent versés sur Commons par le musée ou par quelques habitués, et quelques photos y restent des copies de l'image du musée.*

## Comment ça marche

```mermaid
sequenceDiagram
    actor V as Le visiteur (téléphone ou ordinateur)
    participant S as Le serveur
    V->>S: 1. Envoie une photo ou des mots
    S-->>V: 2. Entoure les œuvres repérées sur la photo
    V->>S: 3. Touche l'œuvre qui l'intéresse
    Note over S: 4. Prépare la recherche : bâtiment ou objet,<br/>noir et blanc ou couleur, légende lue
    Note over S: 5. Compare à 4,8 millions d'images
    Note over S: 6. Classe les notices, du plus ressemblant au moins ressemblant.<br/>Les monuments proches et la légende lue font monter les bonnes notices.
    S-->>V: 7. Notices classées, chacune avec son lien vers POP
```

En haut, ce que fait le visiteur ; sur la ligne du serveur, ce qui se passe en coulisses. Les étapes 2 et 3 ne servent que pour une photo qui montre plusieurs œuvres, comme une salle de musée. Pour une recherche par mots, le serveur passe directement à l'étape 5. La recherche rapide tourne sur des modèles ouverts, sur des serveurs que je loue ; seule exception, pour un vieux tirage, le carton part chez Mistral ou OpenRouter, la photo masquée, pour qu'un modèle en lise la légende. La recherche approfondie y ajoute Mistral Large 4, un modèle ouvert servi par Mistral ou OpenRouter.

## Ce que j'ai essayé

J'ai testé une quinzaine de pistes, chacune mesurée sur les mêmes photos ; la moitié ont été abandonnées.

| Piste | Ce que j'ai mesuré | Décision |
| --- | --- | --- |
| 9 familles de modèles d'image : DINOv2, DINOv3, SigLIP 2, PE-Core, Qwen3-VL-Embedding, EmbeddingGemma 2, MegaLoc ; Gemini et Voyage (fermés) | EmbeddingGemma 2 (ouvert) égale Gemini sur les bâtiments ; MegaLoc le dépasse sur les objets (62 % contre 51 %). DINO, attendu en tête, finit dernier | Gardés : EmbeddingGemma 2 et MegaLoc |
| Doser les deux modèles selon la photo (bâtiment ou objet, noir et blanc ou couleur) | Bâtiments au téléphone : de 18 % à 27 % | Gardé |
| Ajouter des photos Commons aux bâtiments | De 27 % à 37 % | Gardé |
| Position du téléphone | De 32 % à 97 % en favorisant les monuments proches ; 83 % en écartant tout ce qui est à plus de 2 km | Gardé, sans rien écarter |
| Lire la légende du carton (Qwen3-VL 4B, ouvert) | Vieux tirages : de 46 % à 89 % | Gardé |
| Découper le carton pour ne garder que la photo | De 46 % à 21 % : les tirages de POP sont sur le même carton | Abandonné |
| Faire décrire la photo par un modèle de vision, puis chercher ce texte | +6 points sur les objets, mais avec un modèle fermé et plus lent | Non retenu |
| Comparer les détails point par point (ALIKED + LightGlue) | +12 points pour la première réponse en salle, mais 3 s de plus par recherche | Non retenu |
| Contours des œuvres : Grounding DINO, OWLv2, Qwen3-VL | Scores égaux ; Qwen3-VL prend des dizaines de secondes | Gardé : Grounding DINO, le plus léger |
| Montrer d'abord les contours les plus grands et centraux | Photo de salle : de 54 % à 78 % | Gardé |
| Mots : texte des notices, sens de l'image, mélange | 5 %, 17 % et 18 % des descriptions trouvées | Gardé : le mélange |
| Reformuler les mots de la recherche | Moins bon | Abandonné |
| Passer les photos en noir et blanc | Pas de gain | Abandonné |
| Compresser MegaLoc à 1 024 dimensions | −18 points sur les bâtiments | Abandonné |
| Filtre « Musée » | +0,2 point | Abandonné |

## Passer à tout POP

Tout POP est indexé depuis le 3 novembre 2026 : le calcul des vecteurs a pris 6 h 10 sur quatre machines, pour environ 35 €. Le devis fait avant, ci-dessous, prévoyait environ 140 € en 14 heures, ou des étapes, en commençant par les bâtiments pour environ 50 €.

| Option | Images | Coût, marge de 25 % comprise | Durée |
| --- | --- | --- | --- |
| Tout POP | 2 138 564 | ≈ 140 € | ≈ 14 h |
| Une image par monument ou objet | 859 906 | ≈ 57 € | ≈ 6 h |
| Étape 1 : les bâtiments | 729 402 | ≈ 48 € | ≈ 5 h |
| Étape 2 : les objets | 1 409 162 | ≈ 92 € | ≈ 9 h |

Tout POP compte 2,1 millions de notices avec image : Mémoire 1,27 million, Joconde 605 000, Palissy 202 000, Mérimée 40 000, Rose Valland 2 400. Les exports annoncent 4,3 millions d'images, mais la moitié sont des doublons : les images de Mérimée et Palissy sont celles de Mémoire, et 800 000 fichiers Joconde existent sous deux noms.

Le serveur de POP tient le rythme : un test a téléchargé sans erreur de serveur, et tout POP (0,52 To) se téléchargerait en 4 heures environ.

**Qualité à grande échelle.** Plus il y a d'images, plus il y a de sosies. Quand l'index est passé de 22 000 à 137 000 images, la plupart des usages ont perdu 3 à 7 points ; les objets vus sous un autre angle, 18 points, car beaucoup de monnaies et de médailles se ressemblent.

| Usage, bonne notice dans les 10 premiers | 22 000 images | 137 000 images |
| --- | --- | --- |
| Œuvre de musée photographiée par un visiteur | 94 % | 95 % |
| Œuvre dans une photo de salle | 90 % | 87 % |
| Vieux tirage, sans lire la légende | 51 % | 46 % |
| Bâtiment au téléphone, sans position | 25 % | 18 % |
| Objet vu sous un autre angle | 61 % | 43 % |

Tout POP compte 15 fois plus d'images : il faut s'attendre à une nouvelle baisse, surtout pour les objets. Ce qui restreint les candidats la compense : la position du téléphone, la légende lue et les filtres (collection, région, période). C'est aussi ce que la mesure finale devra vérifier.

**Vitesse à grande échelle.** Mesuré sur 3 millions d'images, plus que tout POP : la recherche prenait environ une demi-seconde sur une carte graphique. Le site tourne aujourd'hui sans carte graphique, et une recherche par photo y prend environ 7 secondes. Le démarrage à froid s'allongerait, car il y a plus de données à charger ; il faudrait garder le serveur allumé pendant les tests.

**Hébergement.** Depuis le 3 novembre 2026, le site cherche dans tout POP sur une seule machine Scaleway, à Paris, en rangeant les données autrement : un premier tri rapide garde 2 000 candidats, puis seuls ceux-là sont comparés en détail. Le site a commencé sur une carte graphique L4 ; il tourne aujourd'hui sans carte graphique, sur une POP2-HM-8C-64G, qui coûte 0,42 € par heure allumée et 55,84 € par mois éteinte (ses disques et son adresse). Elle s'éteint seule après une heure sans visiteur.

**Ce que le projet a coûté.** Environ 27 € de calcul pour tous les essais au 19 octobre 2026 (29,70 $ : 22,40 $ chez Modal, 7,30 $ chez OpenRouter), plus les heures de serveur du site en ligne, qui ne sont pas comptées dans ce total. Depuis, le projet Scaleway du ministère a payé environ 41 € pour indexer tout POP et mettre le site en ligne (au 3 novembre 2026).

**Des prix indicatifs.** L'installation actuelle sert aux tests : ses prix ne valent pas devis pour un service en production. Le serveur se loue à l'heure et s'éteint après une heure sans visiteur. L'allumer coûte peu (quelques minutes de serveur, quelques centimes) ; son vrai défaut est l'attente : il faut l'allumer avant une démonstration. Le garder allumé en permanence coûterait environ 363 € par mois (0,42 € × 730 heures, soit 307 €, plus 55,84 € de disques et d'adresse). Il traite une recherche à la fois, environ 7 secondes pour une photo : un service très utilisé demanderait plus de machines. L'hébergement d'un vrai service (disponibilité, hébergeur, plusieurs serveurs) reste à chiffrer.

## Limites et risques

- **Aucun vrai visiteur ne l'a encore utilisé.** Les chiffres viennent de photos de test ; il faut des essais avec de vrais utilisateurs.
- **Sans la position du téléphone, un bâtiment n'est trouvé qu'une fois sur trois.** Ajouter des photos Commons à tous les bâtiments (2 726 sur 3 924 en ont aujourd'hui) est la prochaine piste.
- **Droits des images.** La recherche rapide tourne sur des modèles ouverts que j'héberge ; elle n'envoie à un service d'IA tiers que le carton d'un vieux tirage, la photo masquée, pour que Mistral Large 4 en lise la légende. La recherche approfondie envoie à Mistral ou OpenRouter la photo du visiteur et des vignettes des seules images de POP publiables. Les photos Commons servent seulement à la recherche ; le site n'affiche que des images de POP.

## Prochaines étapes

Feuille de route pour début 2027, dans l'ordre :

1. **Pages juridiques** : mentions légales, données personnelles (les photos de la recherche agentique partent chez OpenRouter), déclaration d'accessibilité.
2. **Mesurer la qualité des recherches avec les visiteurs** : un bouton « bonne notice / pas la bonne » sur chaque résultat, qui complète les jeux de test hors ligne et sert de banc d'essai.
3. **Suivi de l'app** : les erreurs (Sentry) et l'usage (Matomo).
4. **Comptes utilisateurs** et validation des comptes, ProConnect si l'outil vise les agents publics.
5. **Tests avec de vrais utilisateurs**, sur place et en ligne.

Ensuite : essayer de nouveaux modèles (Clipstral de Mistral) sur les jeux de test, un cœur d'agent plus simple, une API plus nette pour l'usage par API et MCP, le passage sur OVH, le déploiement par la CI et un audit de sécurité. Point faible à travailler : un bâtiment photographié sans la position du téléphone ; des photos Commons pour tous les bâtiments aideraient (quelques euros de calcul).

## Annexe : ce que d'autres ont fait

- **Google Lens** (Google, depuis 2017). Compare la photo à un immense index d'images du web. Pour un lieu, il se sert aussi de la position du téléphone pour départager des monuments qui se ressemblent, et il montre une liste de correspondances visuelles plutôt qu'une seule réponse. *J'en reprends la position et la liste de résultats proches.*
- **[Pl@ntNet](https://www.cirad.fr/nos-activites-notre-impact/notre-impact/recits-d-impact/plantnet)** (Cirad, INRAE, Inria, IRD, depuis 2013). Identifie une plante en comparant la photo à environ 2,9 millions d'images, et propose plusieurs espèces classées.
- **[iNaturalist](https://www.inaturalist.org/blog/84677-introducing-the-inaturalist-geomodel)** (Geomodel, depuis 2023). Combine la reconnaissance d'image et le lieu de la photo pour mettre en tête les espèces attendues à cet endroit. *C'est le principe de la position dans MIROIR : favoriser ce qui est proche, sans rien exclure.*
- **[GallicaPix](https://www.erudit.org/en/journals/documentation/2019-v65-n2-documentation04848/1063786ar/)** (BnF, vers 2019). Classe les illustrations de Gallica par genre (photo, dessin, carte) grâce à l'apprentissage profond. *Même terrain, le patrimoine français ; mais la recherche part de mots et de catégories, pas d'une photo.*
- **[Replica](https://www.epfl.ch/labs/dhlab/projects/replica/)** (EPFL et Fondation Giorgio Cini, 2015-2019). Moteur de recherche visuelle sur environ 730 000 photographies d'œuvres d'art : on part d'une image pour trouver les œuvres qui lui ressemblent.

## Lancer, tester, déployer

Il faut Python 3.12 et [uv](https://docs.astral.sh/uv/). Aucun modèle ne tourne sur la machine de développement : ils tournent chez OpenRouter ou sur des machines GPU du projet Scaleway du ministère, effacées à la fin de chaque tâche (voir [docs/developpement.md](docs/developpement.md#scaleway)). Avant le 3 novembre 2026, ils tournaient chez Modal.

```sh
uv sync                    # installe le projet et les outils de développement
cp .env.example .env       # puis indiquez où sont les exports POP et les données
make check                 # format, lint, types, tests : doit passer avant chaque commit
uv run miroir web dev      # le site sur http://localhost:8000, avec de faux modèles
```

Pour mettre en ligne : voir [docs/prototype.md](docs/prototype.md), section Hosting.

## Utiliser MIROIR depuis ChatGPT ou Claude

Le site est aussi un serveur MCP : ChatGPT ou Claude peuvent chercher dans POP à travers MIROIR, seuls. Trois outils : `search` (la recherche rapide, par mots ou par lien vers une photo, avec filtres et position), `fetch` (une notice en entier) et `delegate_search` (l'agent de MIROIR mène la recherche et explique chaque choix ; il peut poser une question, que ChatGPT ou Claude relaie). Chaque client reçoit un jeton secret :

```sh
uv run miroir web mcp-token chatgpt --show   # affiche /mcp/<jeton>
uv run miroir demo install                   # envoie les jetons au site
```

- **ChatGPT** : Réglages → Apps → Paramètres avancés → Mode développeur. « Créer une app », adresse `https://51-159-130-27.sslip.io/mcp/<jeton>`, sans authentification.
- **Claude** : Personnaliser → Connecteurs → « Ajouter un connecteur personnalisé », même adresse, « No sign in ».

La machine doit être allumée (`uv run miroir demo up --type POP2-HM-8C-64G`). Le détail (limites, images, vie privée) est dans [docs/prototype.md](docs/prototype.md#utiliser-miroir-depuis-chatgpt-ou-claude).

## Documentation technique

- [Prototype](docs/prototype.md) : ce qui est en ligne, ses scores, comment le mettre en ligne
- [Développement](docs/developpement.md) : installer, réglages, la commande `miroir`
- [Règles de contribution](CLAUDE.md) et [règles de code](CODING_STANDARDS.md)
- [Spécification fonctionnelle](docs/functional-spec.md) : pour qui, quoi, comment on juge
- [Spécification technique](docs/technical-spec.md) : données, modèles, index, API, évaluation
- [Expériences](docs/experiments.md) et [résultats détaillés](docs/results.md), le carnet de bord des essais
- [Guide T6](docs/t6-guide.md) : écrire à la main les 50 recherches par mots

Les données et les images ne sont pas dans ce dépôt : elles viennent des exports ouverts de POP.

## Licence

Code publié sous [Licence Ouverte / Open Licence 2.0 (Etalab)](LICENSE). Les notices et les images restent sous les conditions de POP et de leurs auteurs.
