"""
Karınca Kolonisi Algoritması (Ant Colony Optimization - ACO) Motoru.

Bu modül, Gezgin Satıcı Problemi (TSP) ve asimetrik şehir içi kargo dağıtım
rotası optimizasyonu için sıfırdan geliştirilmiş Karınca Kolonisi Algoritmasını
içerir.

Matematiksel Model:
-------------------
1. Geçiş Olasılığı (i düğümünden ziyaret edilmemiş j düğümüne geçiş):
       P(i, j) = [tau(i, j)^alpha * eta(i, j)^beta] / sum_{k in U} [tau(i, k)^alpha * eta(i, k)^beta]
   - tau(i, j): (i, j) kenarındaki feromon yoğunluğu
   - eta(i, j): 1 / d(i, j) sezgisel (görünürlük) bilgisi
   - alpha    : feromon bilgisinin ağırlığı
   - beta     : mesafe (sezgisel) bilgisinin ağırlığı

2. Feromon Güncellemesi (Buharlaşma + Bırakma + Elitist Pekiştirme):
       tau(i, j) <- (1 - rho) * tau(i, j) + sum_{m=1}^{M} Delta_tau^m(i, j) + e * Delta_tau^best(i, j)
   - rho : buharlaşma oranı (0 < rho < 1)
   - Q   : feromon bırakma sabiti (Delta_tau^m = Q / L_m)
   - e   : elitist ağırlık (en iyi global rotayı pekiştirme katsayısı; 0 yapılırsa standart AS)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ACOConfig:
    """Karınca Kolonisi Algoritması çalışma parametreleri."""

    num_ants: int = 30
    num_iterations: int = 120
    alpha: float = 1.0
    beta: float = 3.0
    evaporation_rate: float = 0.45
    q: float = 100.0
    elitist_weight: float = 2.0
    initial_pheromone: float = 1.0
    start_index: int = 0
    seed: Optional[int] = 42

    def validate(self, num_nodes: int) -> None:
        """Parametre geçerliliğini denetler."""
        if num_nodes < 2:
            raise ValueError("Rota optimizasyonu için en az 2 lokasyon gereklidir.")
        if self.num_ants < 1:
            raise ValueError("Karınca sayısı (num_ants) en az 1 olmalıdır.")
        if self.num_iterations < 1:
            raise ValueError("İterasyon sayısı (num_iterations) en az 1 olmalıdır.")
        if self.alpha < 0.0 or self.beta < 0.0:
            raise ValueError("alpha ve beta değerleri negatif olamaz.")
        if not (0.0 < self.evaporation_rate < 1.0):
            raise ValueError("Buharlaşma oranı (evaporation_rate) 0 ile 1 arasında olmalıdır.")
        if self.q <= 0.0:
            raise ValueError("Feromon bırakma sabiti (q) pozitif olmalıdır.")
        if self.elitist_weight < 0.0:
            raise ValueError("Elitist ağırlık (elitist_weight) negatif olamaz.")
        if self.initial_pheromone <= 0.0:
            raise ValueError("Başlangıç feromonu (initial_pheromone) pozitif olmalıdır.")
        if not (0 <= self.start_index < num_nodes):
            raise ValueError(
                f"start_index 0 ile {num_nodes - 1} arasında olmalıdır."
            )


@dataclass
class ACOResult:
    """ACO çalışması tamamlandığında üretilen sonuç nesnesi."""

    best_route: List[int]
    best_cost: float
    best_history: List[float]
    iteration_best_history: List[float]
    iteration_avg_history: List[float]
    elapsed_seconds: float
    final_pheromone: np.ndarray
    config: ACOConfig


ProgressCallback = Callable[[int, int, float], None]


class AntColonyOptimizer:
    """
    Asimetrik veya simetrik maliyet matrisleri üzerinde kapalı tur (TSP)
    çözümü üreten Karınca Kolonisi Algoritması (ACO) sınıfı.
    """

    MIN_PHEROMONE = 1e-10
    EPSILON_DISTANCE = 1e-6

    def __init__(
        self,
        cost_matrix: np.ndarray,
        config: Optional[ACOConfig] = None,
    ) -> None:
        self.cost_matrix = np.asarray(cost_matrix, dtype=np.float64)
        self._validate_matrix(self.cost_matrix)

        self.num_nodes = self.cost_matrix.shape[0]
        self.config = config if config is not None else ACOConfig()
        self.config.validate(self.num_nodes)

        self.rng = np.random.default_rng(self.config.seed)

        # Feromon matrisi (tau): başlangıçta tüm kenarlarda eşit yoğunluk
        self.pheromone = np.full(
            (self.num_nodes, self.num_nodes),
            self.config.initial_pheromone,
            dtype=np.float64,
        )
        np.fill_diagonal(self.pheromone, 0.0)

        # Sezgisel bilgi matrisi (eta = 1 / maliyet): kısa kenarlar daha cazip
        self.heuristic = self._build_heuristic_matrix(self.cost_matrix)

    @staticmethod
    def _validate_matrix(matrix: np.ndarray) -> None:
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Maliyet matrisi N x N kare matris olmalıdır.")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Maliyet matrisi NaN veya sonsuz değer içeremez.")
        if np.any(matrix < 0):
            raise ValueError("Maliyet matrisi negatif değer içeremez.")

    @classmethod
    def _build_heuristic_matrix(cls, matrix: np.ndarray) -> np.ndarray:
        """Görünürlük matrisini (eta_ij = 1 / d_ij) hesaplar."""
        safe_cost = np.where(matrix > cls.EPSILON_DISTANCE, matrix, cls.EPSILON_DISTANCE)
        heuristic = 1.0 / safe_cost
        np.fill_diagonal(heuristic, 0.0)
        return heuristic

    def calculate_route_cost(self, route: Sequence[int]) -> float:
        """Verilen yönlü kapalı turun toplam maliyetini (mesafe veya süre) hesaplar."""
        total = 0.0
        for idx in range(len(route) - 1):
            total += float(self.cost_matrix[route[idx], route[idx + 1]])
        return total

    def _select_next_node(self, current_node: int, unvisited: List[int]) -> int:
        """
        Rulet tekerleği (olasılıksal seçim) yöntemi ile ziyaret edilmemiş
        düğümler arasından bir sonraki durağı seçer.
        """
        candidates = np.array(unvisited, dtype=np.int64)

        tau = self.pheromone[current_node, candidates]
        eta = self.heuristic[current_node, candidates]

        # Çekicilik: (tau^alpha) * (eta^beta)
        desirability = (tau ** self.config.alpha) * (eta ** self.config.beta)
        total = float(np.sum(desirability))

        if total <= 0.0 or not np.isfinite(total):
            # Sayısal taşma/sıfırlanma durumunda eşit olasılıklı güvenli seçim
            chosen_idx = int(self.rng.integers(0, len(candidates)))
            return int(candidates[chosen_idx])

        probabilities = desirability / total
        # Kayan nokta toplam sapmalarını gidermek için son normalizasyon
        probabilities = probabilities / np.sum(probabilities)

        chosen_node = int(self.rng.choice(candidates, p=probabilities))
        return chosen_node

    def _construct_ant_tour(self) -> List[int]:
        """Tek bir karıncanın depodan çıkıp tüm mağazaları gezerek depoya dönüş turunu kurar."""
        start = self.config.start_index
        route: List[int] = [start]
        unvisited: List[int] = [node for node in range(self.num_nodes) if node != start]

        current = start
        while unvisited:
            next_node = self._select_next_node(current, unvisited)
            route.append(next_node)
            unvisited.remove(next_node)
            current = next_node

        # Depoya geri dönüş
        route.append(start)
        return route

    def _update_pheromones(
        self,
        ant_routes: Sequence[Sequence[int]],
        ant_costs: Sequence[float],
        global_best_route: Sequence[int],
        global_best_cost: float,
    ) -> None:
        """
        Feromon buharlaşması, karınca bazlı feromon bırakma ve (etkinse)
        elitist en iyi rota pekiştirme adımını uygular.
        """
        # 1. Buharlaşma: eski izlerin etkisini azaltarak yerel minimumlardan kaçınmayı sağlar
        self.pheromone *= 1.0 - self.config.evaporation_rate

        # 2. Her karıncanın kendi tur kalitesiyle ters orantılı feromon bırakması
        for route, cost in zip(ant_routes, ant_costs):
            if cost <= self.EPSILON_DISTANCE:
                continue
            deposit = self.config.q / cost
            for idx in range(len(route) - 1):
                u, v = route[idx], route[idx + 1]
                self.pheromone[u, v] += deposit

        # 3. Elitist pekiştirme: şu ana kadar bulunan en iyi global rotayı güçlendirir
        if self.config.elitist_weight > 0.0 and global_best_cost > self.EPSILON_DISTANCE:
            elitist_deposit = self.config.elitist_weight * (self.config.q / global_best_cost)
            for idx in range(len(global_best_route) - 1):
                u, v = global_best_route[idx], global_best_route[idx + 1]
                self.pheromone[u, v] += elitist_deposit

        # Sayısal alt sınır ve köşegen sıfırlama
        np.maximum(self.pheromone, self.MIN_PHEROMONE, out=self.pheromone)
        np.fill_diagonal(self.pheromone, 0.0)

    def run(self, progress_callback: Optional[ProgressCallback] = None) -> ACOResult:
        """
        ACO optimizasyon döngüsünü çalıştırır ve yakınsama geçmişiyle birlikte
        en iyi rotayı döndürür.
        """
        start_time = time.perf_counter()

        global_best_route: List[int] = []
        global_best_cost: float = float("inf")

        best_history: List[float] = []
        iteration_best_history: List[float] = []
        iteration_avg_history: List[float] = []

        for iteration in range(1, self.config.num_iterations + 1):
            ant_routes: List[List[int]] = []
            ant_costs: List[float] = []

            for _ in range(self.config.num_ants):
                route = self._construct_ant_tour()
                cost = self.calculate_route_cost(route)
                ant_routes.append(route)
                ant_costs.append(cost)

                if cost < global_best_cost:
                    global_best_cost = cost
                    global_best_route = list(route)

            iter_best = float(min(ant_costs))
            iter_avg = float(np.mean(ant_costs))

            best_history.append(global_best_cost)
            iteration_best_history.append(iter_best)
            iteration_avg_history.append(iter_avg)

            self._update_pheromones(
                ant_routes=ant_routes,
                ant_costs=ant_costs,
                global_best_route=global_best_route,
                global_best_cost=global_best_cost,
            )

            if progress_callback is not None:
                progress_callback(iteration, self.config.num_iterations, global_best_cost)

        elapsed = time.perf_counter() - start_time

        return ACOResult(
            best_route=global_best_route,
            best_cost=round(global_best_cost, 4),
            best_history=best_history,
            iteration_best_history=iteration_best_history,
            iteration_avg_history=iteration_avg_history,
            elapsed_seconds=round(elapsed, 3),
            final_pheromone=self.pheromone.copy(),
            config=self.config,
        )


def nearest_neighbor_baseline(
    cost_matrix: np.ndarray,
    start_index: int = 0,
) -> Tuple[List[int], float]:
    """
    Karşılaştırma amacıyla açgözlü En Yakın Komşu (Nearest Neighbor) sezgisel
    algoritması ile temel bir rota üretir.
    """
    matrix = np.asarray(cost_matrix, dtype=np.float64)
    n = matrix.shape[0]
    unvisited = set(range(n))
    unvisited.remove(start_index)

    route = [start_index]
    current = start_index
    total_cost = 0.0

    while unvisited:
        next_node = min(unvisited, key=lambda node: matrix[current, node])
        total_cost += float(matrix[current, next_node])
        route.append(next_node)
        unvisited.remove(next_node)
        current = next_node

    total_cost += float(matrix[current, start_index])
    route.append(start_index)
    return route, round(total_cost, 4)
