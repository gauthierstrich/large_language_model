# Plan de développement d'un LLM (Architecture GPT)

## Objectif
Développer un modèle de langage (petit/moyen format pour l'expérimentation) basé sur une architecture **Transformer Decoder-only** classique (type GPT), sans MoE ni raisonnement avancé (Chain of Thought) dans un premier temps.

---

## 1. Préparation des données (Pre-training)
- **Nettoyage** : filtrage, déduplication et normalisation du corpus texte.
- **Tokenisation** : entraînement/utilisation d'un encodeur **BPE** (*Byte Pair Encoding*).
- **Dataset & Batching** : création des séquences d'entraînement (context window) et préparation des batchs.

## 2. Architecture du modèle (Transformer Decoder-only)
1. **Embeddings** :
   - Token Embeddings (conversion des IDs BPE en vecteurs).
   - Encodage positionnel (absolu ou RoPE).
2. **Blocs Transformer (répétés $N$ fois)** :
   - **Normalisation** (`LayerNorm` ou `RMSNorm`, idéalement en Pre-Norm).
   - **Causal Self-Attention** : Multi-Head Attention masquée (pour ne pas voir les tokens futurs) + connexion résiduelle.
   - **Normalisation** + **FFN / MLP** + connexion résiduelle.
   - *Évolution future* : remplacer le MLP par un **MoE** (*Mixture of Experts*) si la VRAM disponible le permet.
3. **Tête de sortie (LM Head)** :
   - Projection linéaire vers la taille du vocabulaire (logits).
   - **Softmax** (pour l'inférence / génération) ou **Cross-Entropy Loss** (pendant l'entraînement).

## 3. Entraînement (Pre-training)
- Boucle d'entraînement classique : calcul de la Cross-Entropy Loss, rétropropagation, optimiseur (ex: `AdamW`) et scheduler de learning rate.

## 4. Post-training (Alignement & Spécialisation)
- **SFT** (*Supervised Fine-Tuning*) : apprentissage sur des paires prompt / réponse pour apprendre le format conversationnel.
- **RLAIF / LLM-as-a-Judge** : utilisation d'agents IA externes plus performants (via OpenCode, ex: DeepSeek 4.1 Flash en usage illimité) pour évaluer les réponses du modèle, fournir un feedback et/ou générer des paires de préférences (ex: pour du **DPO** ou **GRPO**).

## 5. Infrastructure (Hardware)
- Entraînement sur **Google Colab** avec GPU **Nvidia T4**, **L4** ou **A100** selon la disponibilité (adapté pour un modèle de petite taille, ex: quelques dizaines à centaines de millions de paramètres).
