# Guide complet de Post-Training — Phase 1 : Supervised Fine-Tuning (SFT)

Ce guide décrit étape par étape comment réaliser la phase de **Supervised Fine-Tuning (SFT)** sur le checkpoint pré-entraîné `checkpoints/ckpt_step_39999.pt`, en s'appuyant directement sur l'architecture et les modules existants du projet.

---

## 1. Bilan vérifié de ton modèle (point de départ)

Avant de lancer le SFT, voici les caractéristiques exactes de ton checkpoint et leurs implications concrètes :

| Caractéristique | Valeur vérifiée | Implication pour le SFT |
| :--- | :--- | :--- |
| **Paramètres uniques** | ~110,3 M (`134,9 M` dans `state_dict` avec embeddings liés) | Capacité mémoire limitée : privilégier la **qualité et la concision** plutôt que la quantité brute. |
| **Architecture** | `d_model=768`, `n_layers=12`, `n_heads=12`, `d_ff=3072`, `RMSNorm`, embeddings positionnels absolus | Pas de `RoPE` : la fenêtre maximale est **strictement limitée à 1024 tokens**. |
| **`context_length`** | `1024` tokens | Tout exemple SFT > 1024 tokens doit être **exclu** (ne pas tronquer au milieu d'une réponse). |
| **Tokenizer** | BPE 32 000 tokens (`<\|endoftext\|>`, `<\|pad\|>`) | **Crucial** : utiliser exactement le `tokenizer.json` issu du pre-training FineWeb-2 (sur Drive), jamais un tokenizer local de dev. |
| **Pre-training vu** | 40 000 steps × 65 536 tok/step ≈ **2,62B tokens** | Légèrement au-dessus de l'optimum Chinchilla (~2,2B). `val_loss = 3.0304` (perplexité ≈ 20,7), base saine et prête pour le SFT. |
| **`dropout`** | `0.0` dans le preset `gpt2` | Possible de le passer à `0.05` ou `0.1` en SFT (sans casser les poids) pour limiter l'overfitting. |

---

## 2. Choisir et construire la meilleure source de données

Pour un modèle de 110M paramètres, le risque numéro 1 en SFT est de lui donner des données trop longues, trop complexes (raisonnement multi-étapes / maths avancées) ou bruitées.

### Sources recommandées (Hugging Face)
1. **Source principale recommandée** : **`OpenLLM-France/Luciole-PostTraining-Dataset-1.1`** — subset **`sft_instruct`** uniquement.
   - *À ne pas utiliser* : `sft_thinking` (les chaînes de raisonnement sont trop longues pour 1024 tokens et hors de portée d'un 110M).
   - *Atout majeur pour la suite* : le même dépôt contient `dpo_instruct`, ce qui assurera une continuité parfaite pour ta Phase 2 (RL/DPO).
2. **Source complémentaire / alternative** : **`angeluriot/french_instruct`** (~276k conversations 100 % françaises).
   - Très utile si tu veux un seul dataset homogène, ou pour compléter `Luciole` avec des dialogues simples et variés.
3. **Option légère** : **`bofenghuang/vigogne-instruct-v2`** (+ `vigogne-chat`), utile pour des instructions courtes et directes.

### Règles de filtrage (étape la plus importante)
Quelle que soit la source retenue, applique ce pipeline de nettoyage avant de tokeniser :

1. **Langue** : vérifier que le prompt et la réponse sont bien en français (éliminer les fuites d'anglais ou de code pur si ton objectif est un assistant francophone généraliste).
2. **Longueur stricte (`<= 1024` tokens)** :
   - Formater chaque conversation avec ton gabarit (voir Section 3), puis la tokeniser avec ton `tokenizer.json`.
   - **Rejeter** toute conversation dépassant `1024` tokens (idéalement, viser une majorité d'exemples entre `64` et `768` tokens).
   - **Rejeter** les réponses trop courtes ou vides (ex. `< 10` tokens) qui apprennent au modèle à répondre par un seul mot.
3. **Qualité & variété** :
   - Écarter les exemples contenant de longs blocs de code, du JSON brut répétitif ou des raisonnements mathématiques de plusieurs pages.
   - Privilégier : questions/réponses factuelles simples, reformulation, résumé, rédaction courte, dialogue naturel.
4. **Volume cible** :
   - **Train** : **30 000 à 60 000 exemples** propres (soit environ **10 à 25 millions de tokens**).
   - **Validation** : **1 000 à 2 000 exemples** (split aléatoire fixe avec une seed, ~2–5 %).
   - *Pourquoi pas 250 000 exemples ?* À 110M paramètres, un volume trop grand provoque du *catastrophic forgetting* (le modèle perd la richesse linguistique acquise sur FineWeb-2) sans gagner en capacité de raisonnement.

---

## 3. Formatage des conversations (sans modifier le tokenizer)

Ton tokenizer ([llm/data/tokenizer.py](file:///Users/strichgauthier/Desktop/LLM/llm/data/tokenizer.py)) définit déjà :
- `EOS_TOKEN = "<|endoftext|>"`
- `PAD_TOKEN = "<|pad|>"`

**Recommandation** : n'ajoute pas de nouveaux tokens spéciaux (`<|im_start|>`, etc.). Ajouter des tokens oblige à redimensionner `token_emb` et `lm_head` avec des vecteurs initialisés aléatoirement, ce qui déstabilise un petit modèle.

Utilise plutôt un **gabarit texte simple et constant** :

```text
### Utilisateur :
{message_utilisateur}

### Assistant :
{reponse_assistant}<|endoftext|>
```

En **multi-tours** :

```text
### Utilisateur :
{tour_1_user}

### Assistant :
{tour_1_assistant}

### Utilisateur :
{tour_2_user}

### Assistant :
{tour_2_assistant}<|endoftext|>
```

> **Important** : l'EOS `<|endoftext|>` à la fin de la réponse est indispensable pour que `model.generate(..., eos_token_id=eos_id)` sache exactement quand s'arrêter en inférence.

---

## 4. Dataset PyTorch, Padding et Loss Masking

En pre-training, `TokenMemmapDataset` découpe un flux continu de tokens. En SFT, tu dois créer un **`SFTDataset`** qui fonctionne **exemple par exemple**.

### Principe du Loss Masking (`-100`)
Dans [llm/models/gpt.py](file:///Users/strichgauthier/Desktop/LLM/llm/models/gpt.py#L99-L102), la loss est calculée avec :
```python
loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
```
Par défaut dans PyTorch, `F.cross_entropy` utilise `ignore_index=-100`. Tu n'as donc **aucune modification à faire dans `GPT.forward`** :
- Pour chaque exemple, construis la séquence complète `tokens = prompt_ids + response_ids + [eos_id]`.
- Décalage standard :
  - `inputs = tokens[:-1]`
  - `targets = tokens[1:]`
- **Masquage** : remplace par `-100` dans `targets` :
  1. Tous les indices correspondant aux tokens du **prompt** (`### Utilisateur : ...\n\n### Assistant :\n`). Le modèle ne doit être pénalisé que sur ce que l'assistant génère (y compris `<|endoftext|>`).
  2. Tous les indices de **padding**.

### Pourquoi le padding à droite fonctionne sans modifier `GPT`
Dans un Transformer causal (Decoder-only), chaque position `t` ne regarde que les positions `<= t`.
- Si tu fais du **right-padding** (ajouter `pad_id` à la fin de `inputs` jusqu'à la longueur max du batch, ou `1024`), les tokens de padding à droite **n'influencent jamais** les représentations des vrais tokens situés avant eux.
- Comme leurs `targets` valent `-100`, ils ne contribuent pas au gradient.
- **Astuce performance** : utilise un `collate_fn` dynamique qui padde chaque batch à la longueur de la séquence la plus longue du batch (plutôt que toujours à `1024`), ce qui accélère nettement l'entraînement.

---

## 5. Chargement du checkpoint et boucle d'entraînement

### Attention au chargement du checkpoint !
Contrairement à une reprise de pre-training (`--resume`), pour le SFT :
- **Charger uniquement** `payload["model_state_dict"]` et `payload["model_config"]`.
- **Ne PAS charger** `optimizer_state_dict`, `scaler_state_dict`, ni `step` : tu démarres une nouvelle phase d'optimisation à `step = 0` avec un optimiseur AdamW neuf et un nouveau scheduler.
- Tu peux réutiliser directement la classe `Trainer` de [llm/training/trainer.py](file:///Users/strichgauthier/Desktop/LLM/llm/training/trainer.py) (elle accepte n'importe quel `DataLoader` renvoyant `(inputs, targets)`).
- Optionnel : instancier `GPT` avec `dataclasses.replace(model_config, dropout=0.05)` avant `load_state_dict(...)` pour ajouter une légère régularisation.

### Hyperparamètres recommandés (GPT-2 110M sur Colab A100 / L4 / T4)

| Hyperparamètre | Valeur recommandée | Justification |
| :--- | :--- | :--- |
| **Learning rate (`learning_rate`)** | **`3e-5`** (plage sûre : `2e-5` à `5e-5`) | 10× plus bas qu'en pre-training (`3e-4`) pour ne pas détruire les poids existants. |
| **Min LR (`min_lr`)** | `3e-6` (10 % du peak LR) | Cosine decay doux jusqu'à la fin. |
| **Warmup (`warmup_steps`)** | ~5 % du total de steps | Stabilise les premiers gradients SFT. |
| **Batch size effectif** | **32 à 64 séquences / step** | Ex. `batch_size=8`, `grad_accum=4` (ou `16 × 2` sur A100). |
| **Nombre d'époques** | **2 à 3 époques max** | Ex. 45 000 exemples / 64 batch ≈ 700 steps/époque → **1 400 à 2 100 steps** au total. |
| **Weight decay** | `0.01` à `0.05` | Plus léger qu'en pre-training (`0.1`). |
| **Grad clip** | `1.0` | Identique au pre-training. |
| **Eval & Save interval** | Tous les `100` à `200` steps | Le SFT est court (~15–30 min sur A100) ; il faut surveiller l'overfitting de près. |

---

## 6. Évaluation et validation avant de passer à la Phase 2 (RL/DPO)

Ne te fie pas uniquement à la `val_loss` :

1. **Courbe de `val_loss`** : elle doit descendre rapidement pendant l'époque 1, puis se stabiliser à l'époque 2. Si elle remonte à l'époque 3, garde le checkpoint de fin d'époque 2.
2. **Test qualitatif systématique** : prépare un petit fichier fixe de **20 à 30 prompts de test en français** couvrant :
   - Questions simples (*"Quelle est la capitale de la France ?"*, *"Explique la photosynthèse simplement."*)
   - Reformulation / résumé court
   - Rédaction courte (*"Écris un email poli pour demander un rendez-vous."*)
   - Refus / limites (*"Invente un poème de 4 vers sur la mer."*)
3. **Test avec `scripts/generate.py`** : formate toujours le prompt exactement comme pendant le SFT (`### Utilisateur :\n...\n\n### Assistant :\n`), avec `temperature=0.7` et `top_k=40` (ou `temperature=0.0` pour vérifier la cohérence déterministe).
4. **Critères pour passer à la Phase 2 (DPO / RLAIF)** :
   - Le modèle répond en français fluide.
   - Il respecte le format et s'arrête proprement sur `<|endoftext|>` (ne continue pas à inventer un nouveau `### Utilisateur :`).
   - Il répond à la question posée plutôt que de compléter le prompt comme un article web.

---

## 7. Checklist résumée

- [ ] Récupérer le `tokenizer.json` exact du pre-training FineWeb-2 (depuis Drive).
- [ ] Télécharger `OpenLLM-France/Luciole-PostTraining-Dataset-1.1` (`sft_instruct`) et/ou `angeluriot/french_instruct`.
- [ ] Filtrer les exemples : français uniquement, longueur `<= 1024` tokens, réponses non triviales, cible **30k–60k exemples** (+ 1k–2k val).
- [ ] Implémenter le formatage `### Utilisateur : ... ### Assistant : ...<|endoftext|>`.
- [ ] Implémenter `SFTDataset` + `collate_fn` (right-padding + masquage `-100` sur prompt et padding).
- [ ] Charger uniquement `model_state_dict` depuis `ckpt_step_39999.pt` (fresh optimizer, `step=0`, `lr=3e-5`, 2–3 époques).
- [ ] Évaluer sur 20–30 prompts fixes et sélectionner le meilleur checkpoint SFT avant la Phase 2 (DPO).
