import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from avl_tree import AVLTree
from utils import calculate_statistics, confidence_interval_95, composite_index, print_statistics_table

class IrisAVLClassifier:
    """Classificador baseado em árvores AVL construídas por espécie.
    Fluxo: carregar dados -> normalizar -> construir árvores -> classificar -> reportar estatísticas.
    """
    def __init__(self):
        self.trees = {}
        self.feature_names = []
        self.species_names = []
        self.df = None
        self.global_mean = None
        self.global_std = None
        
    def load_data(self):
        """Carrega o conjunto de dados Iris e calcula médias/desvios globais."""
        print("Carregando conjunto de dados Iris...")
        iris = load_iris()
        self.df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        self.df['species'] = iris.target_names[iris.target]
        self.feature_names = iris.feature_names
        self.species_names = iris.target_names
        
        # Calcula estatísticas e dps morte
        features_data = self.df[self.feature_names].values
        self.global_mean = np.mean(features_data, axis=0)
        self.global_std = np.std(features_data, axis=0, ddof=1)
        
        print(f"Conjunto de dados carregado: {len(self.df)} amostras, {len(self.feature_names)} características")
        print(f"Espécies presentes: {', '.join(self.species_names)}")
        
    def build_trees(self):
        """Constrói uma árvore AVL para cada espécie usando índice composto normalizado."""
        print("\nConstruindo árvores AVL por espécie...")
        
        # Inicializa árvores
        for species in self.species_names:
            self.trees[species] = AVLTree()
        
        # Insere os dados nas árvores com indice 
        for idx, row in self.df.iterrows():
            species = row['species']
            features = row[self.feature_names].values
            
            # Normaliza features usando estatísticas globais
            normalized_features = (features - self.global_mean) / self.global_std
            
            # Cria índice composto com pesos: sepal_length=0.2, sepal_width=0.2, petal_length=0.3, petal_width=0.3
            weights = [0.2, 0.2, 0.3, 0.3]
            composite_key = float(np.dot(normalized_features, weights))
            
            self.trees[species].insert(composite_key, idx)
        
        # Resumindo a AVL
        print("\nResumo das Árvores AVL:")
        print("-" * 50)
        for species, tree in self.trees.items():
            print(f"{species:<12} | Altura: {tree.get_tree_height():<2} | Nós: {tree.get_size():<2}")
    
    def classify_sample(self, sample_features):
        """Classifica uma amostra por índice composto e retorno da espécie mais próxima."""
        # Normaliza a amostra
        normalized_sample = (np.array(sample_features) - self.global_mean) / self.global_std
        
        # Calcula índice composto
        weights = [0.2, 0.2, 0.3, 0.3]
        sample_key = float(np.dot(normalized_sample, weights))
        
        # Encontra a espécie em menor distância
        best_species = None
        min_distance = float('inf')
        
        for species, tree in self.trees.items():
            closest_key, closest_idx = tree.find_closest(sample_key)
            if closest_key is not None:
                distance = abs(sample_key - closest_key)
                if distance < min_distance:
                    min_distance = distance
                    best_species = species
        
        return best_species, min_distance
    
    def calculate_confidence_intervals(self, feature='petal length (cm)'):
        """Calcula e imprime intervalos de confiança de 95% por espécie para uma característica."""
        print(f"\nIntervalos de Confiança (95%) para '{feature}':")
        print("-" * 60)
        
        for species in self.species_names:
            species_data = self.df[self.df['species'] == species][feature]
            mean, ci_lower, ci_upper = confidence_interval_95(species_data)
            print(f"{species:<12} | Média: {mean:.2f} | IC 95%: [{ci_lower:.2f}, {ci_upper:.2f}]")
    
    def generate_statistics_report(self):
        """Gera relatório de estatísticas (média, mediana, desvio) por espécie e geral."""
        species_stats = {}
        
        for species in self.species_names:
            species_data = self.df[self.df['species'] == species]
            species_stats[species] = {}
            
            for feature in self.feature_names:
                feature_data = species_data[feature]
                species_stats[species][feature] = calculate_statistics(feature_data)
        
        # Adiciona as bomba de estatística
        species_stats['GERAL'] = {}
        for feature in self.feature_names:
            feature_data = self.df[feature]
            species_stats['GERAL'][feature] = calculate_statistics(feature_data)
        
        print_statistics_table(species_stats)
        return species_stats
    
    def run_classification_tests(self):
        """Executa testes práticos de classificação com amostras conhecidas."""
        print("\nTestes de Classificação:")
        print("-" * 50)
        
        # Amostras de teste
        test_samples = [
            ([5.1, 3.5, 1.4, 0.2], "setosa (esperado)"),
            ([7.0, 3.2, 4.7, 1.4], "versicolor (esperado)"),
            ([6.3, 3.3, 6.0, 2.5], "virginica (esperado)"),
            ([5.0, 3.0, 3.0, 1.0], "teste intermediário")
        ]
        
        for sample, description in test_samples:
            predicted_species, distance = self.classify_sample(sample)
            print(f"Amostra {sample}")
            print(f"   Classificada como: {predicted_species} (distância: {distance:.4f})")
            print(f"   {description}")
            print()

def main():
    """Ponto de entrada: inicializa, constrói, reporta e valida a solução."""
    print("="*80)
    print("PROJETO ÁRVORE AVL - CLASSIFICAÇÃO IRIS")
    print("="*80)
    
    classifier = IrisAVLClassifier()
    
    classifier.load_data()
    
    classifier.build_trees()
    
    classifier.calculate_confidence_intervals('petal length (cm)')
    
    classifier.generate_statistics_report()
    
    classifier.run_classification_tests()
    
    print("="*80)
    print("acaba aqui xd")
    print("="*80)

if __name__ == "__main__":
    main()
