"""segdoc: segmentação hierárquica de documentos manuscritos históricos.

Pipeline: regiões (U-Net multiclasse) -> linhas (HPP + seam carving) -> palavras.
"""

__version__ = "0.0.1"