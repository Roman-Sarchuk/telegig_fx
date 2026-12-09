import os
import hashlib
import re
import threading
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import config

# Пріоритет 0: системний спам, шукачі роботи, військовий рекрутинг, FTD-арбітраж
TRASH_RE = re.compile(
    r"("
    r"повідомляйте\s+адміну\s+групи|"
    r"на\s+ніч\s+група\s+зачиняється|"
    r"шука(ю|ємо)\s+(роботу|підробіток|халтур)|"
    r"бригада\s+гарантує|укладання\s+контракту|\bбзвп\b|запрошує\s+добровольців|"
    r"\bftd\b"
    r")",
    re.IGNORECASE,
)

# Пріоритет 1: строго разові халтурки (1–3 дні, декор/монтаж, щоденний кеш) -> буст у клас 2 (GIG)
GIG_RE = re.compile(
    r"("
    r"на\s+[123]\s+дн[іья]|"
    r"на\s+один\s+день|"
    r"на\s+(завтра|сьогодні)|"
    r"разов[аийуе]\s+(підробіток|робот|халтур|оформлен)|"
    r"прикра[сш](ит|ат|анн|енн)|"
    r"декоруванн|монтаж\s+(святкових\s+)?декорацій|"
    r"оформленн[яі]\s+(вітрин|точ|магазин|залу|фотозон)|"
    r"монтаж\s*/?\s*демонтаж|"
    r"розвантаж(ит|уват|енн)|"
    r"перенести\s+меблі|"
    r"масовк[аиу]|"
    r"підзаробити|"
    r"розрахунок\s+(щодня|одразу|в\s+кінці|на\s+руки|після\s+зміни)|"
    r"оплата\s+(щодня|одразу|в\s+кінці\s+дня|після\s+зміни)"
    r")",
    re.IGNORECASE,
)

# Пріоритет 1.5: гнучкі / студентські / вихідні винятки -> рятують від STOP_RE, але НЕ форсять клас 2 (GIG)
FLEX_RE = re.compile(
    r"("
    r"підробляти|на\s+підробіток|як\s+підробіток|"
    r"(частков|неповн|тимчасов)[аоїу]\s+зайнят|"
    r"(вихідн[огоих]\s+дн|тільки\s+(субот|вихідн|сб)|на\s+(вихідні|сб\s*[-–—]\s*нд|суботу\s*(та|і)\s*неділю))|"
    r"(підійде|підходить)\s+(також\s+)?для\s+студент"
    r")",
    re.IGNORECASE,
)

# Пріоритет 2: жорсткі редфлаги повної зайнятості (із захистом від адрес 13/4 та дат 15/12)
STOP_RE = re.compile(
    r"("
    r"(?<!\d)[2-6]\s*[/\\]\s*[1-4](?!\d)|"
    r"\bпн\s*[-–—]\s*(пт|сб)\b|"
    r"понеділок\s*[-–—]\s*(п['’ʼ]ятниц|субот)|"
    r"(субот[аи]\s*(та|і|й)\s*)?неділ[яі]\s*[-–—]+\s*вихідн|"
    r"завжди\s+вихідний\s+неділя|"
    r"нічн[іи]\s+змін|цілодобов|"
    r"тільки\s+повна|на\s+повну\s+зайнятість|"
    r"досвід\s+(роботи\s+)?від\s+[1-9]"
    r")",
    re.IGNORECASE,
)

URL_RE = re.compile(r"https?://\S+|t\.me/\S+", re.IGNORECASE)
# Ловить +380 756 983 662, + 380 (67)85 80 755, 050−464−82−46, (095) 272-57-48 тощо
PHONE_RE = re.compile(
    r"(?:\+\s*38|38)?[\s\-–—−]*\(?0[\s\-–—−]*\(?\d{2}\)?(?:[\s\-–—−]*\d){7}"
)
TG_USER_RE = re.compile(r"@[a-zA-Z0-9_]{4,32}")
NON_TEXT_RE = re.compile(r"[^\w\s\.,!?;:/\-\+%₴$€'’ʼ]", re.UNICODE)

def clean_text(text: str) -> str:
    """Очищує пост від контактів, лінків і зайвих символів перед ембедінгом."""
    t = URL_RE.sub(" ", text)
    t = PHONE_RE.sub(" ", t)
    t = TG_USER_RE.sub(" ", t)
    t = NON_TEXT_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def text_fingerprint(cleaned_text: str) -> str:
    """Швидкий SHA-256 хеш очищеного тексту для миттєвої дедуплікації до виклику ML."""
    normalized = re.sub(r"\s+", " ", cleaned_text.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def extract_contacts(text: str) -> list[str]:
    """Витягує номери телефонів і Telegram-юзернейми для шапки картки."""
    phones = [re.sub(r"\s+", " ", m.group(0)).strip() for m in PHONE_RE.finditer(text)]
    users = [m.group(0) for m in TG_USER_RE.finditer(text)]
    # Унікальні контакти зі збереженням порядку
    seen: set[str] = set()
    result: list[str] = []
    for item in phones + users:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result[:4]


def softmax_np(x: np.ndarray, temp: float = config.CENTROID_TEMP) -> np.ndarray:
    shifted = (x - np.max(x)) / temp
    e = np.exp(shifted)
    return e / np.sum(e)


class JobClassifierMLP(nn.Module):
    def __init__(self, embedding_dim: int = config.EMBEDDING_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 3),  # 0=TRASH, 1=REGULAR, 2=GIG
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLEngine:
    def __init__(self):
        self._lock = threading.Lock()
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
        self.centroids: dict[int, np.ndarray] = {}
        self.mlp: Optional[JobClassifierMLP] = None

    def encode(self, cleaned_text: str) -> np.ndarray:
        vec = self.embedder.encode(
            f"passage: {cleaned_text}",
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vec, dtype=np.float32)

    def encode_batch(self, cleaned_texts: list[str]) -> np.ndarray:
        prefixed = [f"passage: {t}" for t in cleaned_texts]
        vecs = self.embedder.encode(
            prefixed,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=16,
        )
        return np.asarray(vecs, dtype=np.float32)

    @staticmethod
    def regex_stage(text: str) -> tuple[str, bool]:
        """
        Каскад:
        0) TRASH_RE -> миттєвий REJECT (системний спам, шукачі, військові контракти).
        1) GIG_RE   -> PASS + is_gig_trigger=True (разові халтурки, щоденний кеш).
        2) FLEX_RE  -> PASS + is_gig_trigger=False (часткова зайнятість, студенти, вихідні — рятує від 5/2).
        3) STOP_RE  -> REJECT (5/2, 2/2, пн-сб, неділя вихідний, цілодобово).
        4) Решта    -> PASS у ML-шар.
        """
        if TRASH_RE.search(text):
            return "REJECT", False
        if GIG_RE.search(text):
            return "PASS", True
        if FLEX_RE.search(text):
            return "PASS", False
        if STOP_RE.search(text):
            return "REJECT", False
        return "PASS", False

    @staticmethod
    def is_duplicate(vec: np.ndarray, recent_vecs: list[np.ndarray]) -> bool:
        if not recent_vecs:
            return False
        matrix = np.vstack(recent_vecs)
        sims = matrix @ vec
        return bool(np.max(sims) >= config.DEDUP_SIMILARITY)

    def rebuild_centroids(self, dataset: list[tuple[np.ndarray, int, int]]) -> dict[int, int]:
        """Перераховує зважені центроїди для класів 0, 1, 2."""
        by_class: dict[int, list[tuple[np.ndarray, float]]] = {0: [], 1: [], 2: []}
        for vec, label, is_synth in dataset:
            if label in by_class:
                w = config.SYNTHETIC_SAMPLE_WEIGHT if is_synth else config.REAL_SAMPLE_WEIGHT
                by_class[label].append((vec, w))

        new_centroids: dict[int, np.ndarray] = {}
        counts: dict[int, int] = {}
        for cls in (0, 1, 2):
            items = by_class[cls]
            counts[cls] = len(items)
            if not items:
                continue
            vecs = np.vstack([v for v, _ in items])
            weights = np.array([w for _, w in items], dtype=np.float32)[:, None]
            mean_vec = np.sum(vecs * weights, axis=0) / np.sum(weights)
            norm = np.linalg.norm(mean_vec)
            new_centroids[cls] = (mean_vec / norm).astype(np.float32) if norm > 0 else mean_vec

        with self._lock:
            self.centroids = new_centroids
        return counts

    def load_weights_if_exists(self) -> bool:
        if not os.path.exists(config.MLP_WEIGHTS_PATH):
            return False
        model = JobClassifierMLP(config.EMBEDDING_DIM)
        state = torch.load(config.MLP_WEIGHTS_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        with self._lock:
            self.mlp = model
        return True

    def train_model(self, dataset: list[tuple[np.ndarray, int, int]]) -> dict:
        """Оновлює центроїди та навчає PyTorch MLP з урахуванням ваг класів і реальних міток."""
        counts = self.rebuild_centroids(dataset)
        total = sum(counts.values())

        if any(counts.get(c, 0) < config.MIN_SAMPLES_PER_CLASS_FOR_MLP for c in (0, 1, 2)):
            return {
                "mlp_trained": False,
                "total": total,
                "counts": counts,
                "message": (
                    f"Центроїди оновлено, але для MLP треба мінімум "
                    f"{config.MIN_SAMPLES_PER_CLASS_FOR_MLP} прикладів у кожному класі."
                ),
            }

        X = np.vstack([v for v, _, _ in dataset]).astype(np.float32)
        y = np.array([lbl for _, lbl, _ in dataset], dtype=np.int64)
        sample_w = np.array(
            [
                config.SYNTHETIC_SAMPLE_WEIGHT if is_s else config.REAL_SAMPLE_WEIGHT
                for _, _, is_s in dataset
            ],
            dtype=np.float32,
        )

        try:
            X_tr, X_val, y_tr, y_val, w_tr, _ = train_test_split(
                X, y, sample_w, test_size=0.2, stratify=y, random_state=42
            )
        except ValueError:
            X_tr, X_val, y_tr, y_val, w_tr, _ = train_test_split(
                X, y, sample_w, test_size=0.2, random_state=42
            )

        cls_weights = compute_class_weight(
            class_weight="balanced", classes=np.array([0, 1, 2]), y=y_tr
        )
        cls_weights_t = torch.tensor(cls_weights, dtype=torch.float32)

        torch.manual_seed(42)
        model = JobClassifierMLP(config.EMBEDDING_DIM)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
        loss_fn = nn.CrossEntropyLoss(weight=cls_weights_t, reduction="none")

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long)
        w_tr_t = torch.tensor(w_tr, dtype=torch.float32)

        model.train()
        for _ in range(70):
            optimizer.zero_grad()
            logits = model(X_tr_t)
            loss = (loss_fn(logits, y_tr_t) * w_tr_t).mean()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.tensor(X_val, dtype=torch.float32))
            val_preds = torch.argmax(val_logits, dim=-1).numpy()

        val_acc = float(accuracy_score(y_val, val_preds))
        val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))

        # Атомарне збереження ваг
        tmp_path = config.MLP_WEIGHTS_PATH + ".tmp"
        torch.save(model.state_dict(), tmp_path)
        os.replace(tmp_path, config.MLP_WEIGHTS_PATH)

        with self._lock:
            self.mlp = model

        return {
            "mlp_trained": True,
            "total": total,
            "counts": counts,
            "val_acc": val_acc,
            "val_f1": val_f1,
        }

    def predict(
        self, vec: np.ndarray, classifier_mode: str, is_gig_trigger: bool
    ) -> tuple[int, np.ndarray]:
        with self._lock:
            centroids = dict(self.centroids)
            mlp = self.mlp

        # 1. Векторні ймовірності (центроїди)
        if len(centroids) == 3:
            sims = np.array([float(np.dot(vec, centroids[c])) for c in (0, 1, 2)], dtype=np.float32)
            probs_centroid = softmax_np(sims, temp=config.CENTROID_TEMP)
        else:
            probs_centroid = np.array([0.34, 0.33, 0.33], dtype=np.float32)

        # 2. Вибір режиму інференсу
        if classifier_mode == "CENTROID" or mlp is None:
            probs = probs_centroid
        else:
            with torch.no_grad():
                tensor_x = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
                logits = mlp(tensor_x).squeeze(0)
                probs_mlp = torch.softmax(logits, dim=-1).numpy()

            if classifier_mode == "MLP":
                probs = probs_mlp
            else:  # ENSEMBLE
                probs = config.MLP_WEIGHT * probs_mlp + (1.0 - config.MLP_WEIGHT) * probs_centroid

        # 3. Гібридне рішення (з урахуванням GIG_RE)
        pred_class = int(np.argmax(probs))
        if probs[2] >= config.GIG_PROB_THRESHOLD:
            pred_class = 2
        elif is_gig_trigger and probs[0] < 0.80:
            pred_class = 2

        return pred_class, probs