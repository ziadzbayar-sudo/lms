"""Every algorithm, with what the lab shows about it.

The texts are for learners of recommender systems, in French: what the
method does, its steps, its formula, its limits. ``sources`` lists the files
the lab may display, in reading order; only files named here can be read,
never a path sent by a client.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import parameters as p
from .association import AssociationRules
from .base import Algorithm
from .best_rated import BestRated
from .bm25 import BM25
from .embeddings import Embeddings
from .embeddings_mmr import EmbeddingsMMR
from .hybrid_cascade import HybridCascade
from .hybrid_content_mmr import HybridContentMMR
from .hybrid_switching import HybridSwitching
from .hybrid_weighted import HybridWeighted
from .implicit_als import ImplicitALS
from .item_knn import ItemKNN
from .jaccard import Jaccard
from .lsa import LSA
from .newest import Newest
from .popular import Popular
from .progression import Progression
from .random_baseline import RandomBaseline
from .tfidf import Tfidf
from .tfidf_mmr import TfidfMMR
from .trending import Trending
from .user_knn import UserKNN

FamilyId = Literal["baselines", "content", "collaborative", "rules", "hybrid"]


@dataclass(frozen=True, slots=True)
class Family:
    id: FamilyId
    name: str
    description: str


FAMILIES: tuple[Family, ...] = (
    Family(
        "baselines",
        "Méthodes de référence",
        "Des méthodes simples, peu ou pas personnalisées : le niveau que toute méthode "
        "plus élaborée doit dépasser, et le repli quand on ne sait rien de l’apprenant.",
    ),
    Family(
        "content",
        "Basées sur le contenu",
        "Comparer ce que l’on sait de l’apprenant (intérêts, cours suivis) au texte des cours.",
    ),
    Family(
        "collaborative",
        "Filtrage collaboratif",
        "Apprendre des choix des autres apprenants : ceux qui ont suivi les mêmes cours que "
        "vous ont suivi ensuite… Il faut un historique et une communauté.",
    ),
    Family(
        "rules",
        "Règles pédagogiques",
        "Des règles écrites par des enseignants : le bon niveau, l’étape suivante, la "
        "continuité d’un thème.",
    ),
    Family(
        "hybrid",
        "Hybrides",
        "Combiner les familles pour cumuler leurs forces : contenu pour les nouveaux venus, "
        "collaboratif ensuite, règles pour garder un parcours cohérent.",
    ),
)

_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Spec:
    id: str
    name: str
    family: FamilyId
    summary: str
    steps: tuple[str, ...]
    formula: str
    limitations: tuple[str, ...]
    algorithm: Algorithm
    parameters: Mapping[str, p.Parameter] = field(default_factory=dict)
    sources: tuple[str, ...] = ()
    #: Needs the optional sentence-embedding model.
    semantic: bool = False
    #: Personalised: uses the learner's profile.
    personalised: bool = True
    #: Also in the original project (kept for comparison).
    original: bool = False
    version: str = "1.0"

    def read_sources(self) -> list[tuple[str, str]]:
        return [(f"app/recommenders/{name}", (_ROOT / name).read_text()) for name in self.sources]


_VECTOR_SOURCES = ("vectors.py", "base.py")
_MMR = {"lambda": p.MMR_LAMBDA, "candidate_pool": p.MMR_POOL}
_EASIER = p.choice(
    "Cours plus faciles",
    "Proposer ou non des cours d’un niveau inférieur à celui de l’apprenant.",
    "exclude",
    {"exclude": "Ne pas proposer", "allow": "Proposer pour réviser"},
)
_COLLABORATIVE_SOURCES = ("collaborative.py", "base.py")
_FUSION_WEIGHT = "Poids dans la fusion (0 : composante ignorée)."

SPECS: tuple[Spec, ...] = (
    # --- Baselines ---------------------------------------------------------------
    Spec(
        "popular",
        "Popularité",
        "baselines",
        "Les cours suivis par le plus grand nombre d’apprenants.",
        (
            "Compter les apprenants inscrits à chaque cours.",
            "Écarter les cours déjà suivis par l’apprenant.",
            "Trier par nombre décroissant, puis par identifiant en cas d’égalité.",
        ),
        "score(i) = nombre d’apprenants distincts inscrits à i",
        (
            "Identique pour tous : aucune personnalisation.",
            "Renforce les cours déjà populaires ; un nouveau cours n’apparaît jamais.",
        ),
        Popular(),
        sources=("popular.py", "base.py"),
        personalised=False,
        original=True,
    ),
    Spec(
        "random",
        "Aléatoire",
        "baselines",
        "Un tirage au hasard : le plancher de toute évaluation.",
        (
            "Mélanger les cours candidats avec un générateur initialisé par l’apprenant "
            "et la graine.",
            "Garder les K premiers.",
        ),
        "P(i dans la liste) = K / nombre de candidats",
        ("Aucune pertinence : sert uniquement de point de comparaison.",),
        RandomBaseline(),
        {"seed": p.integer("Graine", "Changer la graine change le tirage.", 0, 0, 1_000_000)},
        sources=("random_baseline.py",),
        personalised=False,
    ),
    Spec(
        "newest",
        "Nouveautés",
        "baselines",
        "Les cours publiés le plus récemment.",
        ("Trier les cours candidats par date de publication décroissante.",),
        "score(i) = 1 / (1 + jours depuis la publication)",
        ("Non personnalisé ; un cours ancien et excellent n’apparaît jamais.",),
        Newest(),
        sources=("newest.py",),
        personalised=False,
    ),
    Spec(
        "trending",
        "Tendances",
        "baselines",
        "Les cours qui attirent des apprenants en ce moment.",
        (
            "Retenir les inscriptions de la fenêtre récente.",
            "Pondérer chacune par 0,5^(âge / demi-vie) : une inscription d’hier compte "
            "plus qu’une du mois dernier.",
            "Trier par somme décroissante.",
        ),
        "score(i) = Σ_{inscriptions récentes} 0,5^(âge / demi-vie)",
        (
            "Non personnalisé.",
            "Sensible aux effets de mode et aux inscriptions groupées d’une même classe.",
        ),
        Trending(),
        {
            "window_days": p.integer(
                "Fenêtre (jours)", "Seules les inscriptions de cette période comptent.", 30, 1, 365
            ),
            "half_life_days": p.number(
                "Demi-vie (jours)",
                "Âge auquel une inscription ne compte plus que pour moitié.",
                7.0,
                0.5,
                180.0,
            ),
        },
        sources=("trending.py",),
        personalised=False,
    ),
    Spec(
        "best_rated",
        "Mieux notés",
        "baselines",
        "Les cours dont les leçons sont jugées utiles, avec une moyenne bayésienne.",
        (
            "Compter les réponses « utile » et « pas utile » aux leçons de chaque cours.",
            "Calculer la proportion globale r d’avis utiles.",
            "Rapprocher le taux de chaque cours de r, d’autant plus qu’il a peu d’avis.",
        ),
        "score(i) = (u_i + m·r) / (u_i + n_i + m)",
        (
            "Non personnalisé.",
            "Les apprenants qui répondent ne sont pas forcément représentatifs.",
        ),
        BestRated(),
        {
            "prior_weight": p.number(
                "Poids a priori m",
                "Nombre d’avis imaginaires au taux global ajoutés à chaque cours.",
                5.0,
                0.0,
                100.0,
            )
        },
        sources=("best_rated.py",),
        personalised=False,
    ),
    Spec(
        "jaccard",
        "Mots en commun (Jaccard)",
        "baselines",
        "La part de mots partagés entre le profil et le cours, sans pondération.",
        (
            "Former l’ensemble des mots du profil (intérêts, titres et mots-clés des cours "
            "suivis) et celui de chaque cours.",
            "Diviser le nombre de mots communs par le nombre de mots distincts.",
        ),
        "J(A, B) = |A ∩ B| / |A ∪ B|",
        (
            "Tous les mots pèsent autant ; une description longue dilue le score.",
            "Ni synonymes ni variantes : « réseau » et « réseaux » diffèrent.",
        ),
        Jaccard(),
        {"profile_source": p.PROFILE_SOURCE},
        sources=("jaccard.py", "text.py"),
        original=True,
    ),
    # --- Content-based ---------------------------------------------------------------
    Spec(
        "tfidf",
        "TF-IDF + cosinus",
        "content",
        "La référence lexicale : les mots distinctifs pèsent plus que les mots courants.",
        (
            "Construire un texte par cours : titre (deux fois), thème, mots-clés, résumé, "
            "description, titres des modules et des leçons.",
            "Apprendre TF-IDF sur le catalogue : mots et paires de mots, 1 + log(tf), "
            "normalisation L2.",
            "Former le vecteur du profil : somme des intérêts et des cours suivis pondérés.",
            "Trier par similarité cosinus, puis par identifiant.",
        ),
        "score(u, i) = cos(TF-IDF(i), Σ v(intérêt) + Σ w_h · TF-IDF(h))",
        (
            "Aucun synonyme : « IA » et « intelligence artificielle » n’ont rien en commun.",
            "Profil vide ou sans mot du catalogue : repli sur la popularité.",
        ),
        Tfidf(),
        {"profile_source": p.PROFILE_SOURCE},
        sources=("tfidf.py", "lexical.py", *_VECTOR_SOURCES, "text.py"),
        original=True,
    ),
    Spec(
        "tfidf_mmr",
        "TF-IDF + MMR",
        "content",
        "La pertinence TF-IDF, diversifiée pour éviter les doublons.",
        (
            "Calculer la pertinence TF-IDF.",
            "Retenir les meilleurs candidats.",
            "Choisir un à un le cours qui équilibre pertinence et différence avec les cours "
            "déjà choisis.",
        ),
        "MMR(i) = λ · pertinence(i) − (1 − λ) · max_{j choisi} cos(i, j)",
        (
            "Un réordonnancement : la pertinence reste celle de TF-IDF.",
            "Plus de diversité peut signifier un peu moins de pertinence.",
        ),
        TfidfMMR(),
        {"profile_source": p.PROFILE_SOURCE, **_MMR},
        sources=("tfidf_mmr.py", "mmr.py", "tfidf.py", *_VECTOR_SOURCES),
        original=True,
    ),
    Spec(
        "bm25",
        "BM25",
        "content",
        "La fonction de classement des moteurs de recherche : saturation des répétitions "
        "et normalisation par la longueur.",
        (
            "Compter les mots de chaque cours.",
            "Chaque intérêt est une requête ; chaque cours suivi en fournit une (titre, thème, "
            "mots-clés).",
            "Additionner les scores BM25 des requêtes, pondérés comme pour TF-IDF.",
            "Diviser par le meilleur score : le premier cours vaut 1.",
        ),
        "BM25(q, d) = Σ idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/moy))",
        (
            "Comme TF-IDF, ignore les synonymes.",
            "Les scores ne sont comparables qu’au sein d’une même liste.",
        ),
        BM25(),
        {
            "profile_source": p.PROFILE_SOURCE,
            "k1": p.number(
                "k1 (saturation)",
                "Plus k1 est grand, plus les répétitions d’un mot continuent de compter.",
                1.2,
                0.0,
                3.0,
            ),
            "b": p.number(
                "b (longueur)",
                "1 pénalise pleinement les cours longs ; 0 ignore la longueur.",
                0.75,
                0.0,
                1.0,
            ),
        },
        sources=("bm25.py", *_VECTOR_SOURCES, "text.py"),
    ),
    Spec(
        "lsa",
        "LSA (thèmes latents)",
        "content",
        "Des thèmes appris du catalogue par décomposition de la matrice TF-IDF : des mots "
        "voisins se rejoignent sans modèle téléchargé.",
        (
            "Calculer la matrice TF-IDF cours × mots.",
            "La factoriser par SVD tronquée en k dimensions latentes.",
            "Projeter le profil dans le même espace.",
            "Trier par cosinus.",
        ),
        "X ≈ U_k Σ_k V_kᵀ ; score(u, i) = cos(U_k Σ_k [i], projection(profil))",
        (
            "Les thèmes ne valent que ce que vaut le catalogue : grossiers s’il est petit.",
            "Les dimensions n’ont pas de nom lisible.",
        ),
        LSA(),
        {
            "profile_source": p.PROFILE_SOURCE,
            "components": p.integer(
                "Dimensions k",
                "Nombre de thèmes latents (au plus le nombre de cours moins un).",
                50,
                2,
                300,
            ),
        },
        sources=("lsa.py", "lexical.py", *_VECTOR_SOURCES),
    ),
    Spec(
        "embeddings",
        "Embeddings de phrases + cosinus",
        "content",
        "Rapprocher les cours par le sens, même sans mot commun.",
        (
            "Préparer le modèle multilingue Sentence Transformers sur le serveur.",
            "Encoder le texte de chaque cours (mis en cache).",
            "Encoder chaque intérêt ; ajouter les cours suivis pondérés.",
            "Trier par cosinus entre vecteurs normalisés.",
        ),
        "score(u, i) = cos(e(i), Σ e(intérêt) + Σ w_h · e(h))",
        (
            "Modèle à installer et à préparer ; plus lent que TF-IDF.",
            "Le modèle ne lit que les premières centaines de mots de chaque cours.",
        ),
        Embeddings(),
        {"profile_source": p.PROFILE_SOURCE},
        sources=("embeddings.py", "semantic.py", *_VECTOR_SOURCES),
        semantic=True,
        original=True,
    ),
    Spec(
        "embeddings_mmr",
        "Embeddings + MMR",
        "content",
        "Proximité de sens et diversité.",
        (
            "Calculer la pertinence sémantique.",
            "Appliquer MMR avec la similarité sémantique entre cours.",
        ),
        "MMR(i) = λ · cos(e(i), profil) − (1 − λ) · max_{j choisi} cos(e(i), e(j))",
        (
            "Mêmes limites que les embeddings.",
            "Une diversité de sens n’est pas une progression pédagogique.",
        ),
        EmbeddingsMMR(),
        {"profile_source": p.PROFILE_SOURCE, **_MMR},
        sources=("embeddings_mmr.py", "mmr.py", "embeddings.py", *_VECTOR_SOURCES),
        semantic=True,
        original=True,
    ),
    Spec(
        "hybrid_content_mmr",
        "TF-IDF + embeddings + MMR",
        "content",
        "Mots exacts et sens combinés, puis diversifiés.",
        (
            "Calculer les pertinences lexicale et sémantique.",
            "Les mélanger avec le poids α, ainsi que les similarités entre cours.",
            "Appliquer MMR.",
        ),
        "pertinence = α · TF-IDF + (1 − α) · embeddings ; puis MMR",
        (
            "Reste basé sur le contenu : aucun signal des autres apprenants.",
            "Les cosinus des deux espaces n’ont pas la même échelle ; α se règle par évaluation.",
        ),
        HybridContentMMR(),
        {
            "profile_source": p.PROFILE_SOURCE,
            **_MMR,
            "alpha": p.number(
                "α (part lexicale)", "1 : TF-IDF seul ; 0 : embeddings seuls.", 0.5, 0.0, 1.0
            ),
        },
        sources=("hybrid_content_mmr.py", "tfidf.py", "embeddings.py", "mmr.py", "vectors.py"),
        semantic=True,
        original=True,
    ),
    # --- Collaborative filtering ------------------------------------------------------
    Spec(
        "item_knn",
        "k-NN sur les cours",
        "collaborative",
        "« Les apprenants qui ont suivi ce cours ont aussi suivi… » : deux cours sont proches "
        "quand les mêmes apprenants les suivent.",
        (
            "Former la matrice apprenants × cours de la communauté (anonyme).",
            "Calculer la similarité cosinus entre colonnes, atténuée quand peu d’apprenants "
            "ont suivi les deux cours.",
            "Garder les k cours les plus proches de chaque cours.",
            "Additionner les similarités aux cours de l’historique, pondérées.",
        ),
        "sim(i, j) = cos(r_i, r_j) · n_ij / (n_ij + s) ; score(u, i) = Σ_h w_h · sim_k(i, h)",
        (
            "Démarrage à froid : il faut un historique, et des apprenants qui l’ont partagé.",
            "Favorise les cours déjà suivis par beaucoup ; un cours nouveau n’a pas de voisins.",
        ),
        ItemKNN(),
        {
            "neighbours": p.integer(
                "Voisins k", "Nombre de cours similaires gardés pour chaque cours.", 20, 1, 200
            ),
            "shrinkage": p.number(
                "Régularisation s",
                "Atténue les similarités qui reposent sur peu d’apprenants en commun.",
                5.0,
                0.0,
                100.0,
            ),
        },
        sources=("item_knn.py", *_COLLABORATIVE_SOURCES),
    ),
    Spec(
        "user_knn",
        "k-NN sur les apprenants",
        "collaborative",
        "Les apprenants au parcours le plus proche du vôtre votent pour les cours qu’ils ont "
        "suivis.",
        (
            "Comparer l’historique de l’apprenant à celui de chaque membre de la communauté "
            "(cosinus).",
            "Garder les k plus proches.",
            "Chaque voisin vote pour ses cours, avec un poids égal à sa similarité.",
        ),
        "score(u, i) = Σ_{v ∈ N_k(u)} sim(u, v) · r_vi / Σ sim(u, v)",
        (
            "Coûteux sur une grande communauté : chaque apprenant est comparé à tous.",
            "Bruyant quand les historiques sont courts.",
        ),
        UserKNN(),
        {
            "neighbours": p.integer(
                "Voisins k", "Nombre d’apprenants proches consultés.", 30, 1, 500
            )
        },
        sources=("user_knn.py", *_COLLABORATIVE_SOURCES),
    ),
    Spec(
        "implicit_als",
        "Factorisation implicite (ALS)",
        "collaborative",
        "Des facteurs latents appris des inscriptions, achèvements et favoris (Hu, Koren et "
        "Volinsky, 2008), avec une explication par cours de l’historique.",
        (
            "Préférence p = 1 si l’apprenant a un lien avec le cours ; confiance "
            "c = 1 + α · poids.",
            "Apprendre des vecteurs apprenants et cours par moindres carrés alternés.",
            "Calculer le vecteur de l’apprenant servi à partir des vecteurs des cours.",
            "Décomposer chaque score en contributions des cours suivis : la plus forte explique.",
        ),
        "min Σ c_ui (p_ui − x_uᵀ y_i)² + λ (Σ ‖x_u‖² + Σ ‖y_i‖²)",
        (
            "Facteurs sans signification lisible ; réglages (f, λ, α) à évaluer.",
            "Démarrage à froid comme tout filtrage collaboratif.",
        ),
        ImplicitALS(),
        {
            "factors": p.integer("Facteurs f", "Dimension des vecteurs latents.", 16, 2, 64),
            "regularisation": p.number(
                "Régularisation λ",
                "Pénalise les grands vecteurs (surapprentissage).",
                0.1,
                0.001,
                10.0,
            ),
            "alpha": p.number(
                "Confiance α",
                "Combien un lien fort (cours terminé) compte plus qu’une absence de lien.",
                10.0,
                1.0,
                100.0,
            ),
            "iterations": p.integer(
                "Itérations", "Nombre d’alternances des moindres carrés.", 10, 1, 50
            ),
        },
        sources=("implicit_als.py", *_COLLABORATIVE_SOURCES),
    ),
    Spec(
        "association",
        "Règles d’association",
        "collaborative",
        "« 62 % des apprenants de ce cours ont aussi suivi… » : les cours souvent suivis ensemble.",
        (
            "Compter, pour chaque cours suivi h et chaque candidat i, les apprenants qui ont "
            "suivi les deux.",
            "Garder les règles h → i assez fréquentes et de lift suffisant.",
            "Noter chaque candidat par la confiance de sa meilleure règle.",
        ),
        "confiance(h → i) = n(h, i) / n(h) ; lift = confiance / (n(i) / N)",
        (
            "Ignore les poids et ne regarde qu’un cours suivi à la fois.",
            "Peu de règles fiables tant que la communauté est petite.",
        ),
        AssociationRules(),
        {
            "min_count": p.integer(
                "Support minimal",
                "Nombre minimal d’apprenants ayant suivi les deux cours.",
                3,
                1,
                100,
            ),
            "min_lift": p.number(
                "Lift minimal",
                "1 : la règle doit faire au moins aussi bien que le hasard.",
                1.0,
                0.0,
                10.0,
            ),
        },
        sources=("association.py", *_COLLABORATIVE_SOURCES),
    ),
    # --- Pedagogical rules ----------------------------------------------------------------
    Spec(
        "progression",
        "Progression pédagogique",
        "rules",
        "Le bon niveau, l’étape suivante dans un thème, la continuité d’un parcours : des "
        "règles écrites, pas apprises.",
        (
            "Déterminer le niveau : déclaré, sinon le plus haut des cours terminés, sinon "
            "débutant.",
            "Écarter les cours de deux niveaux au-dessus (et, au choix, ceux en dessous).",
            "Attribuer des points : étape suivante 3, même niveau 2, un cran au-dessus 1, thème "
            "suivi +1, intérêt +1.",
            "Trier par points, puis par popularité.",
        ),
        "score(i) = Σ points des règles satisfaites ; i écarté si niveau(i) ≥ niveau(u) + 2",
        (
            "Ne connaît que le niveau et le thème : pas de prérequis fins entre cours.",
            "Des règles fixes : elles ne s’améliorent pas avec les données.",
        ),
        Progression(),
        {"easier": _EASIER},
        sources=("progression.py", "base.py"),
    ),
    # --- Hybrids --------------------------------------------------------------------------
    Spec(
        "hybrid_weighted",
        "Hybride pondéré",
        "hybrid",
        "Contenu, collaboratif, règles et popularité fusionnés par rang ; une composante "
        "impossible est simplement ignorée.",
        (
            "Classer tous les candidats avec TF-IDF, k-NN sur les cours, les règles et la "
            "popularité.",
            "Fusionner : chaque composante m apporte w_m / (60 + rang).",
            "Garder la raison de la composante qui contribue le plus.",
        ),
        "score(i) = Σ_m w_m / (60 + rang_m(i))   (fusion par rang réciproque)",
        (
            "Les poids se règlent par évaluation (étape 11).",
            "La fusion par rang ignore l’ampleur des écarts de score.",
        ),
        HybridWeighted(),
        {
            "w_content": p.number("Poids contenu", _FUSION_WEIGHT, 1.0, 0.0, 5.0),
            "w_collaborative": p.number("Poids collaboratif", _FUSION_WEIGHT, 1.0, 0.0, 5.0),
            "w_rules": p.number("Poids règles", _FUSION_WEIGHT, 0.5, 0.0, 5.0),
            "w_popular": p.number("Poids popularité", _FUSION_WEIGHT, 0.2, 0.0, 5.0),
            "fusion": p.choice(
                "Fusion",
                "Par rang (robuste aux échelles) ou par score normalisé (garde les écarts).",
                "rank",
                {"rank": "Par rang", "score": "Par score normalisé"},
            ),
        },
        sources=("hybrid_weighted.py", "fusion.py"),
    ),
    Spec(
        "hybrid_switching",
        "Hybride à bascule",
        "hybrid",
        "Contenu pour les nouveaux venus, collaboratif dès qu’il y a un historique : la "
        "réponse classique au démarrage à froid.",
        (
            "Si l’apprenant a suivi moins de cours que le seuil : TF-IDF sur son profil.",
            "Sinon : k-NN sur les cours, et TF-IDF si celui-ci ne peut pas classer.",
        ),
        "méthode(u) = TF-IDF si |historique(u)| < seuil, sinon k-NN cours",
        ("Une seule méthode à la fois : aucun cumul des forces.",),
        HybridSwitching(),
        {
            "min_history": p.integer(
                "Seuil d’historique",
                "Nombre de cours suivis à partir duquel le collaboratif prend le relais.",
                2,
                1,
                20,
            )
        },
        sources=("hybrid_switching.py",),
    ),
    Spec(
        "hybrid_cascade",
        "Hybride en cascade",
        "hybrid",
        "Les méthodes proposent, les règles pédagogiques filtrent et réordonnent.",
        (
            "Étape 1 : l’hybride pondéré (sans règles) propose les meilleurs candidats.",
            "Étape 2 : écarter ceux que les règles refusent (trop difficiles, trop faciles).",
            "Réordonner par (1 − β) · score de l’étape 1 + β · points des règles.",
        ),
        "final(i) = (1 − β) · s₁(i) + β · règles(i), pour i admis par les règles",
        (
            "Ne fait jamais apparaître un cours que l’étape 1 n’a pas proposé.",
            "Hérite des limites des règles (niveau et thème seulement).",
        ),
        HybridCascade(),
        {
            "candidate_pool": p.integer(
                "Candidats de l’étape 1", "Nombre de cours proposés avant filtrage.", 30, 1, 200
            ),
            "beta": p.number(
                "β (poids des règles)",
                "0 : filtrer seulement ; 1 : ordonner par les règles seules.",
                0.3,
                0.0,
                1.0,
            ),
            "easier": _EASIER,
        },
        sources=("hybrid_cascade.py", "progression.py", "hybrid_weighted.py"),
    ),
)

REGISTRY: dict[str, Spec] = {spec.id: spec for spec in SPECS}

#: Used when nothing is configured, and for "similar courses".
DEFAULT_ALGORITHM = "tfidf"
FALLBACK_ALGORITHM = "popular"
