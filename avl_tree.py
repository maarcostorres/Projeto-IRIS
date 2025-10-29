# Classe de nó da AVL: armazena chave e valores
class AVLNode:
    """Nó de árvore AVL contendo chave, valor e metadados."""
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.left = None
        self.right = None
        self.height = 1

class AVLTree:
    """Implementação de árvore AVL com inserção e busca pela chave mais próxima."""
    def __init__(self):
        self.root = None
        self.size = 0
    
    def get_height(self, node):
        if not node:
            return 0
        return node.height
    
    def get_balance(self, node):
        if not node:
            return 0
        return self.get_height(node.left) - self.get_height(node.right)
    
    def update_height(self, node):
        if node:
            node.height = 1 + max(self.get_height(node.left), self.get_height(node.right))
    
    def rotate_right(self, y):
        """Rotação simples à direita (corrige caso Left-Left)."""
        x = y.left
        T2 = x.right
        x.right = y
        y.left = T2
        self.update_height(y)
        self.update_height(x)
        return x
    
    def rotate_left(self, x):
        """Rotação simples à esquerda (corrige caso Right-Right)."""
        y = x.right
        T2 = y.left
        y.left = x
        x.right = T2
        self.update_height(x)
        self.update_height(y)
        return y
    
    def insert(self, key, value):
        """Insere (key, value) na árvore, mantendo balanceamento."""
        self.root = self._insert(self.root, key, value)
    
    def _insert(self, node, key, value):
        """Rotina recursiva de inserção com atualização de altura e rotações."""

        if not node:
            self.size += 1
            return AVLNode(key, value)
    
        if key < node.key:
            node.left = self._insert(node.left, key, value)
        elif key > node.key:
            node.right = self._insert(node.right, key, value)
        else:
            node.value = value
            return node
        
        # Atualiza altura
        self.update_height(node)
        
        # Calcula fator de balanceamento
        balance = self.get_balance(node)
        
        # Rotações para balanceamento
        # Caso Left Left
        if balance > 1 and key < node.left.key:
            return self.rotate_right(node)
        
        # Caso Right Right
        if balance < -1 and key > node.right.key:
            return self.rotate_left(node)
        
        # Caso Left Right
        if balance > 1 and key > node.left.key:
            node.left = self.rotate_left(node.left)
            return self.rotate_right(node)
        
        # Caso Right Left
        if balance < -1 and key < node.right.key:
            node.right = self.rotate_right(node.right)
            return self.rotate_left(node)
        
        return node
    
    def find_closest(self, target_key):
        """Retorna (chave_mais_proxima, valor) dado um alvo numérico."""
        # Busca descendente e comparando diferenças
        if not self.root:
            return None, None
        
        closest_node = self.root
        min_diff = abs(target_key - self.root.key)
        
        current = self.root
        while current:
            diff = abs(target_key - current.key)
            if diff < min_diff:
                min_diff = diff
                closest_node = current
            
            if target_key < current.key:
                current = current.left
            elif target_key > current.key:
                current = current.right
            else:
                return current.key, current.value
        
        return closest_node.key, closest_node.value
    
    def get_size(self):
        """Quantidade de nós na árvore (tamanho lógico)."""
        return self.size
    
    def get_tree_height(self):
        """Altura da árvore (níveis), útil para diagnóstico de balanceamento."""
        return self.get_height(self.root)
