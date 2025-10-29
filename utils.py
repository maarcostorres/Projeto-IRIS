import numpy as np
from scipy.stats import norm

"""
Utilitários de estatística e composição de índices para o projeto Iris.
- calculate_statistics: média, mediana, desvio padrão
- confidence_interval_95: intervalo de confiança de 95%
- composite_index: índice ponderado com normalização z-score
- print_statistics_table: impressão legível em português (sem tradução de nomes)
"""

def calculate_statistics(data):
    """Calcula média, mediana e desvio padrão de uma série/array numérica."""
    return {
        'mean': float(np.mean(data)),
        'median': float(np.median(data)),
        'std': float(np.std(data, ddof=1))
    }

def confidence_interval_95(data):
    """Retorna (média, limite_inferior, limite_superior) do IC 95%."""
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    n = len(data)
    ci_lower, ci_upper = norm.interval(0.95, loc=mean, scale=std/np.sqrt(n))
    return float(mean), float(ci_lower), float(ci_upper)

def composite_index(features, weights=None):
    """Cria um índice composto normalizado por z-score e pesos fornecidos."""
    if weights is None:
        weights = [0.2, 0.2, 0.3, 0.3]  # sepal_length, sepal_width, petal_length, petal_width
    
    # Normalização dos scores
    features_array = np.array(features)
    mean = np.mean(features_array, axis=0)
    std = np.std(features_array, axis=0, ddof=1)
    
    normalized = (features_array - mean) / std
    
    composite = np.dot(normalized, weights)
    return composite

def print_statistics_table(species_stats):
    """Imprime uma tabela com estatísticas por espécie e característica (nomes originais)."""
    print("\n" + "="*80)
    print("ESTATÍSTICAS POR ESPÉCIE E CARACTERÍSTICA")
    print("="*80)
    
    header = f"{'Espécie':<12} {'Característica':<18} {'Média':<8} {'Mediana':<8} {'Desvio':<8}"
    print(header)
    print("-" * 80)
    
    for species, features in species_stats.items():
        for feature, stats in features.items():
            print(f"{species:<12} {feature:<18} {stats['mean']:<8.2f} {stats['median']:<8.2f} {stats['std']:<8.2f}")
    
    print("="*80)
