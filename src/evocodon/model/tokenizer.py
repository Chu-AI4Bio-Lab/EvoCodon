import itertools
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict


class BioTokenizer:
    def __init__(self):
        # 1. 特殊 Token
        self.special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
        self.PAD_ID = 0
        self.BOS_ID = 1
        self.EOS_ID = 2
        self.UNK_ID = 3

        # 2. 基础字母表
        self.prot_alphabet = list("ACDEFGHIKLMNPQRSTVWY*")  # 加入 *
        self.bases = ['A', 'C', 'G', 'T']

        # 3. 构建词表
        # Encoder (Protein)
        self.enc_tok2id = {tok: i for i, tok in enumerate(self.special_tokens)}
        for char in self.prot_alphabet:
            if char not in self.enc_tok2id:
                self.enc_tok2id[char] = len(self.enc_tok2id)
        self.enc_id2tok = {v: k for k, v in self.enc_tok2id.items()}

        # Decoder (Codons)
        self.dec_tok2id = {tok: i for i, tok in enumerate(self.special_tokens)}
        self.codons = ["".join(p) for p in itertools.product(self.bases, repeat=3)]
        for codon in self.codons:
            self.dec_tok2id[codon] = len(self.dec_tok2id)
        self.dec_id2tok = {v: k for k, v in self.dec_tok2id.items()}

        # 4. 遗传密码表 (用于约束生成)
        self.genetic_code = self._build_genetic_code()

    @property
    def enc_vocab_size(self):
        # 对齐到 8 的倍数，利于 Tensor Core 计算
        raw = len(self.enc_tok2id)
        return (raw + 7) // 8 * 8

    @property
    def dec_vocab_size(self):
        raw = len(self.dec_tok2id)
        return (raw + 7) // 8 * 8

    def _build_genetic_code(self):
        # 标准遗传密码
        code = {
            'ATA': 'I', 'ATC': 'I', 'ATT': 'I', 'ATG': 'M',
            'ACA': 'T', 'ACC': 'T', 'ACG': 'T', 'ACT': 'T',
            'AAC': 'N', 'AAT': 'N', 'AAA': 'K', 'AAG': 'K',
            'AGC': 'S', 'AGT': 'S', 'AGA': 'R', 'AGG': 'R',
            'CTA': 'L', 'CTC': 'L', 'CTG': 'L', 'CTT': 'L',
            'CCA': 'P', 'CCC': 'P', 'CCG': 'P', 'CCT': 'P',
            'CAC': 'H', 'CAT': 'H', 'CAA': 'Q', 'CAG': 'Q',
            'CGA': 'R', 'CGC': 'R', 'CGG': 'R', 'CGT': 'R',
            'GTA': 'V', 'GTC': 'V', 'GTG': 'V', 'GTT': 'V',
            'GCA': 'A', 'GCC': 'A', 'GCG': 'A', 'GCT': 'A',
            'GAC': 'D', 'GAT': 'D', 'GAA': 'E', 'GAG': 'E',
            'GGA': 'G', 'GGC': 'G', 'GGG': 'G', 'GGT': 'G',
            'TCA': 'S', 'TCC': 'S', 'TCG': 'S', 'TCT': 'S',
            'TTC': 'F', 'TTT': 'F', 'TTA': 'L', 'TTG': 'L',
            'TAC': 'Y', 'TAT': 'Y', 'TAA': '*', 'TAG': '*',
            'TGC': 'C', 'TGT': 'C', 'TGA': '*', 'TGG': 'W',
        }
        return code

    def encode_protein(self, seq: str) -> List[int]:
        """序列 -> ID List (不含 BOS/EOS，由 Dataset 处理)"""
        seq = str(seq).upper().strip()
        return [self.enc_tok2id.get(aa, self.UNK_ID) for aa in seq]

    def encode_cds(self, seq: str) -> List[int]:
        """CDS (包含T) -> Codon ID List"""
        seq = str(seq).upper().strip().replace('U', 'T')  # 容错
        # 简单的长度检查
        ids = []
        for i in range(0, len(seq), 3):
            codon = seq[i:i + 3]
            if len(codon) == 3:
                ids.append(self.dec_tok2id.get(codon, self.UNK_ID))
        return ids

    def decode_cds(self, ids: List[int]) -> str:
        """ID List -> CDS String"""
        res = []
        for i in ids:
            tok = self.dec_id2tok.get(i, "")
            if tok not in self.special_tokens:
                res.append(tok)
        return "".join(res)

    def allowed_codon_ids_for_protein(self, protein_seq: str) -> List[List[int]]:
        """Return strict synonymous decoder ids for each amino-acid position."""
        aa_to_codons = {}
        for codon, amino_acid in self.genetic_code.items():
            aa_to_codons.setdefault(amino_acid, []).append(codon)
        allowed = []
        for amino_acid in str(protein_seq).upper().strip():
            codons = aa_to_codons.get(amino_acid)
            if not codons:
                raise ValueError(f"No synonymous codons are defined for amino acid {amino_acid!r}")
            allowed.append([self.dec_tok2id[codon] for codon in codons])
        return allowed

    def load_species_vectors(self, csv_path: str) -> Tuple[Dict[str, np.ndarray], List[int]]:
        """
        加载物种 Codon Usage 表
        已适配: Header 包含 'Species', 'TTT', 'TTC'...
        """
        if not pd.io.common.file_exists(csv_path):
            print("Warning: Codon usage file not found.")
            return {}, list(range(64))

        # 读取 CSV
        df = pd.read_csv(csv_path)

        # 简单清洗列名空格 (以防 'Species ' 或 ' TTT')
        df.columns = [c.strip() for c in df.columns]

        # 检查关键列是否存在
        if 'Species' not in df.columns:
            print(f"Error: 'Species' column not found in {csv_path}. Columns are: {df.columns.tolist()}")
            return {}, list(range(64))

        # 筛选 3 个碱基组成的列作为密码子列
        codon_cols = [c for c in df.columns if len(c) == 3 and set(c).issubset(set(self.bases))]

        # 获取这些列对应的 Token ID (用于模型中的 logit bias 索引对齐)
        col_indices = [self.dec_tok2id.get(c, 0) for c in codon_cols]

        print(f"Loaded Codon Usage Table: {len(df)} species, {len(codon_cols)} codon columns found.")

        sp_map = {}
        for _, row in df.iterrows():
            # 获取物种名
            sp = str(row['Species']).strip()

            # 获取向量并归一化
            vec = row[codon_cols].values.astype(np.float32)
            if vec.sum() > 0:
                vec = vec / vec.sum()  # 确保和为1
            else:
                vec = np.ones(64, dtype=np.float32) / 64.0

            sp_map[sp] = vec
            # 同时存一个小写版本，增加匹配成功率
            sp_map[sp.lower()] = vec

        return sp_map, col_indices

    # 在 BioTokenizer 类中添加以下方法
    def translate_cds(self, cds_seq: str) -> str:
        """简单的 CDS -> Protein 翻译，遇到 Stop 停止"""
        cds_seq = cds_seq.upper().replace('U', 'T')
        prot = []
        for i in range(0, len(cds_seq), 3):
            codon = cds_seq[i:i + 3]
            if len(codon) < 3: break
            aa = self.genetic_code.get(codon, 'X')
            if aa == '*':  # Stop codon
                break
            prot.append(aa)
        return "".join(prot)
