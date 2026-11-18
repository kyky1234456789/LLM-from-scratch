import regex as re
from itertools import chain
import json


class Byte_Pair_Tokenizer:
    def __init__(self, vocab_size: int, special_tokens: list = [], PAT=None):

        self.vocab_size = vocab_size
        # 默认 GPT-4 级别的正则
        self.PAT = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+""" if PAT is None else PAT
        self.special_tokens = special_tokens

        # 编译正则
        self.special_PAT = None

        # 初始化映射
        self.merges = {}  # (int, int) -> int
        self.merges_bytes = {}
        self.vocab = {idx: bytes([idx]) for idx in range(256)}  # int -> bytes
        self.special_tokens_to_id={}
        self.id_to_special_tokens={}
        # 特殊 Token 处理 (分配在最高 ID 部分)
        if special_tokens is not None and len(special_tokens)>0:
            self.special_PAT = "(" + "|".join(map(re.escape, special_tokens)) + ")"
            self.special_tokens_to_id = {token: self.vocab_size - len(special_tokens) + i
                                         for i, token in enumerate(special_tokens)}
            self.id_to_special_tokens = {v: k for k, v in self.special_tokens_to_id.items()}

    def _get_stats(self, word_counts):
        """统计词频字典中所有相邻 pair 的出现频率"""
        # pair 在所有文本中出现的次数
        counts = {}
        for word, freq in word_counts.items():
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                counts[pair] = counts.get(pair, 0) + freq
        return counts

    def _merge_word_counts(self, word_counts, pair, new_id):
        """在词频字典中执行合并操作"""
        new_word_counts = {}
        # merging pairs
        for word, freq in word_counts.items():
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                    new_word.append(new_id)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word_counts[tuple(new_word)] = freq
        return new_word_counts

    def train(self, text):
        # 1. 初始分词并转为字节流词频表
        if self.special_PAT:
            pieces = re.split(self.special_PAT, text)
        else:
            pieces = [text]
        # 统计词语在文本中出现的次数
        word_counts = {}
        for piece in pieces:
            if piece not in self.special_tokens:
                # continue  # 训练时不统计特殊token
                tokens = re.findall(self.PAT, piece)
                for token in tokens:
                    byte_tuple = tuple(token.encode("utf-8"))
                    word_counts[byte_tuple] = word_counts.get(byte_tuple, 0) + 1

        # 2. 迭代合并
        num_merges = self.vocab_size - 256 - len(self.special_tokens)
        curr_idx = 256
        for i in range(num_merges):
            stats = self._get_stats(word_counts)
            if not stats: break
            # 找到频率最高的 pair
            best_pair = max(stats, key=lambda p:
            (stats[p], ))



            self.vocab[curr_idx] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            # best_pair idx -->byte
            self.merges_bytes[(self.vocab[best_pair[0]],self.vocab[best_pair[1]])] = curr_idx
            self.merges[best_pair] = curr_idx

            # 更新词频表
            word_counts = self._merge_word_counts(word_counts, best_pair, curr_idx)
            print(f"Merge {i + 1}/{num_merges}: {best_pair} -> {curr_idx}")
            curr_idx += 1



    def encode_word(self, word_bytes: list):
        """对单个单词的字节序列进行编码"""
        word = tuple(word_bytes)
        while len(word) >= 2:
            # 找到当前单词中所有存在的 pair 里，在 merges 中最早出现的那个
            stats = {}
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                if pair in self.merges:
                    stats[pair] = self.merges[pair]

            if not stats: break

            # 优先合并在训练中最早产生的 pair (ID 最小的)
            best_pair = min(stats, key=stats.get)
            new_id = self.merges[best_pair]

            # 执行合并
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == best_pair[0] and word[i + 1] == best_pair[1]:
                    new_word.append(new_id)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        return list(word)

    def encode(self, text: str) -> list:
        if not self.special_PAT:
            pieces = [text]
        else:
            pieces = re.split(self.special_PAT, text)

        ids = []
        for piece in pieces:
            if piece in self.special_tokens_to_id:
                ids.append(self.special_tokens_to_id[piece])
            else:
                # 普通文本部分
                tokens = re.findall(self.PAT, piece)
                for token in tokens:
                    byte_list = list(token.encode("utf-8"))
                    ids.extend(self.encode_word(byte_list))
        return ids

    def decode(self, ids: list) -> str:
        part_bytes = []
        for idx in ids:
            if idx in self.id_to_special_tokens:
                # special tokens --> code
                part_bytes.append(self.id_to_special_tokens[idx].encode("utf-8"))
            elif idx in self.vocab:
                part_bytes.append(self.vocab[idx])

        # 拼接所有字节并一次性解码，errors='replace' 处理不完整的 utf-8
        return b"".join(part_bytes).decode("utf-8", errors="replace")

    def save_tokenizer(tokenizer, file_path):
        # 处理 vocab: 将 bytes 转换为 int 列表或 hex 字符串，方便 JSON 存储
        # 因为原本 vocab 是 {id: b'byte_val'}
        vocab_to_save = {str(idx): list(b) for idx, b in tokenizer.vocab.items()}

        # 处理 merges: 将元组键转换为字符串
        # 因为原本 merges 是 {(b'a', b'b'): id}
        # 存为 "97,98": id (假设 97, 98 是字节对应的 int)
        merges_to_save = {f"{k[0]},{k[1]}": v for k, v in tokenizer.merges.items()}

        data = {
            "vocab_size": tokenizer.vocab_size,
            "special_tokens": tokenizer.special_tokens,
            "vocab": vocab_to_save,
            "merges": merges_to_save,
            "special_tokens_to_id": tokenizer.special_tokens_to_id
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        print(f"Tokenizer saved to {file_path}")

    # 使用：
    # save_tokenizer(my_tokenizer, "tokenizer.json")


def load_tokenizer(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 初始化一个空的类实例
    tokenizer = Byte_Pair_Tokenizer(vocab_size=data["vocab_size"],
                                    special_tokens=data["special_tokens"])

    # 恢复数据
    tokenizer.vocab = {int(k): bytes(v) for k, v in data["vocab"].items()}

    # 恢复 merges: 将 " [97],[98]" 还原回 (b'a', b'b')
    tokenizer.merges = {}
    for k, v in data["merges"].items():
        p1_str, p2_str = k.split(",")
        tokenizer.merges[(int(p1_str), int(p2_str))] = v

    tokenizer.special_tokens_to_id = data["special_tokens_to_id"]
    tokenizer.id_to_special_tokens = {v: k for k, v in tokenizer.special_tokens_to_id.items()}

    return tokenizer






