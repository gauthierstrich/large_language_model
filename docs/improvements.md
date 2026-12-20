# Plan d'amélioration du LLM (Roadmap v2)

Ce document synthétise le diagnostic du modèle actuel (`gpt2` ~110,3M paramètres, pré-entraîné sur 2,62B tokens FineWeb-2 FR puis SFT sur 43,6k exemples) et détaille les pistes d'amélioration par ordre d'impact.

---

## 1. État des lieux (v1)

| Composant | État actuel | Diagnostic |
| :--- | :--- | :--- |
| **Pre-training** (`ckpt_step_39999.pt`) | 40 000 steps ≈ **2,62B tokens**, `val_loss = 3.0304` (PPL ≈ 20,7) | Convergence saine (proche Chinchilla ~2,2B), mais **volume de tokens trop faible** pour une bonne mémoire factuelle. |
| **SFT** (`ckpt_step_2729.pt`) | 43 650 exemples, 2 epochs, `val_loss = 1.9172` (`train_loss = 1.8859`) | Pas d'overfitting, format assistant bien appris, mais **aucun alignement (DPO)** pour réduire hallucinations et répétitions. |
| **Taille** | ~110,3M paramètres (`d_model=768`, `n_layers=12`, `n_heads=12`) | Plafond structurel fort en connaissances factuelles et raisonnement. |
| **Architecture** | `RMSNorm`, FlashAttention (`SDPA`), `pos_emb` absolus, `GELU`, `context_length=1024` | Solide, mais datée par rapport aux architectures modernes (Llama 3 / Qwen 2.5 / SmolLM2). |
| **Inférence** | `scripts/generate.py` + `GPT.generate()` | **Corrigé** : ajout du mode `--chat` (gabarit SFT), `--top-p` (nucleus sampling) et `--repetition-penalty`. |

---

## 2. Phase A — Post-training avancé (faible coût GPU, sans ré-entraîner de zéro)

### 2.1 Alignement par DPO (Direct Preference Optimization)
Le SFT seul apprend la *forme* d'une réponse, pas à préférer une réponse concise et exacte à une réponse répétitive ou hallucinée.
- **Dataset recommandé** : `OpenLLM-France/Luciole-PostTraining-Dataset-1.1` — subset **`dpo_instruct`** (cohérent avec le SFT).
- **Méthode** : DPO avec un modèle de référence gelé (`ckpt_step_2729.pt`), `beta = 0.1`, learning rate très bas (`5e-7` à `2e-6`), 1 epoch.
- **Gain attendu** : réduction nette des boucles, réponses plus concises et mieux calibrées.

### 2.2 Qualité et curation du dataset SFT
À petite taille (110M–350M), la **qualité** prime largement sur le volume :
- Filtrer strictement les exemples contenant du bruit, des traductions littérales ou des réponses trop longues.
- Inclure davantage de paires Q&A factuelles courtes, de résumés et de reformulations en français natif.

---

## 3. Phase B — Modernisation de l'architecture (Pre-training v2)

Avant de lancer un nouveau pre-training plus long ou plus grand, moderniser `llm/models/` sur le standard Llama / Qwen :

1. **RoPE (Rotary Position Embeddings)** :
   - Remplacer `self.pos_emb = nn.Embedding(context_length, d_model)` dans `llm/models/gpt.py` par des rotations appliquées sur `Q` et `K` dans `llm/models/attention.py`.
   - Permet d'étendre `context_length` à **2048** (ou 4096) et améliore la généralisation positionnelle.
2. **SwiGLU** :
   - Remplacer le MLP `GELU` dans `llm/models/mlp.py` par un bloc gated `SwiGLU` (`down_proj(F.silu(gate_proj(x)) * up_proj(x))`, avec `d_ff ≈ 8/3 * d_model` arrondi à un multiple de 64 ou 256).
   - Meilleure perplexité à nombre de paramètres et FLOPs équivalents.
3. **GQA (Grouped-Query Attention)** :
   - Réduire le nombre de têtes Key/Value (`n_kv_heads < n_heads`, ex. ratio 4:1) dans `llm/models/attention.py`.
   - Indispensable dès 350M+ paramètres pour réduire le KV-cache et accélérer l'inférence.
4. **KV-Cache en inférence** :
   - Ajouter le support du KV-cache dans `CausalSelfAttention` et `GPT.generate()` pour passer d'une génération en $O(T^2)$ à $O(T)$.

---

## 4. Phase C — Scaling : Taille du modèle & Sur-entraînement

C'est le **levier numéro 1** pour éliminer les hallucinations factuelles (ex. « 30 milliards d'habitants ») et obtenir un modèle réellement utile.

### Règle clé : ne pas grossir le modèle sans augmenter les tokens
L'optimum Chinchilla (~20 tokens/paramètre) optimise le coût d'entraînement, **pas la qualité finale**. Les petits modèles modernes performants (SmolLM2, Qwen2.5, Llama 3.2) sont **fortement sur-entraînés** (50× à 500× plus de tokens par paramètre).

### Configurations cibles selon le budget GPU

| Profil | Taille modèle | Tokens de pre-training | Données recommandées |
| :--- | :--- | :--- | :--- |
| **Budget modéré** | **150M – 350M** (`d_model=1024`, `n_layers=24`) | **15B – 30B tokens** | FineWeb-2 FR filtré + Wikipedia FR + données éducatives/synthétiques FR |
| **Budget élevé** | **500M – 1B** (`d_model=1536–2048`, `n_layers=24–28`) | **30B – 100B+ tokens** | Mélange FineWeb-2 FR + corpus éducatif + code/maths légers |

### Qualité des données de pre-training
- Ajouter un **filtrage qualité** (type FineWeb-Edu / classifieur de qualité pédagogique) et une **déduplication** stricte.
- En fin de pre-training (**annealing / cooldown** sur les derniers 5–10 % de steps), baisser le learning rate vers 0 sur un sous-ensemble **très haute qualité** (Wikipedia FR, manuels, synthétique propre) : gain majeur en factualité pour un coût minime.

---

## 5. Évaluation systématique

Pour mesurer objectivement chaque progrès au lieu de juger sur 2 ou 3 prompts :
- Suivre la **perplexité** sur un jeu de validation fixe (FineWeb-2 FR + Wikipedia FR).
- Mettre en place un petit benchmark automatisé (ex. `lm-evaluation-harness`) sur des tâches françaises : **MMLU-FR**, **ARC-FR**, **HellaSwag-FR** et un set maison de 30–50 questions factuelles simples.
