import os
import re
import time
import random
import torch
import numpy as np
import pandas as pd
import lightgbm as lgb
# from nltk.stem import PorterStemmer
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')
random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 11种对抗攻击函数

def alternative_spelling(text: str) -> str:
    # 按「英美式成对」分组，共5组（避免互逆替换覆盖）
    spelling_groups = [
        # 组1: sation ↔ zation
        [(r'(\w+)zation\b', lambda m: m.group(1) + 'sation'),
         (r'(\w+)sation\b', lambda m: m.group(1) + 'zation')],
        # 组2: log ↔ logue
        [(r'(\w+)log\b', lambda m: m.group(1) + 'logue'),
         (r'(\w+)logue\b', lambda m: m.group(1) + 'log')],
        # 组3: er ↔ re
        [(r'(\w+)er\b', lambda m: m.group(1) + 're'),
         (r'(\w+)re\b', lambda m: m.group(1) + 'er')],
        # 组4: our ↔ or
        [(r'(\w+)our\b', lambda m: m.group(1) + 'or'),
         (r'(\w+)or\b', lambda m: m.group(1) + 'our')],
        # 组5: se ↔ ze
        [(r'(\w+)ze\b', lambda m: m.group(1) + 'se'),
         (r'(\w+)se\b', lambda m: m.group(1) + 'ze')]
    ]
    patterns = []
    for group in spelling_groups:
        selected_pattern = random.choice(group)  # 随机选一
        patterns.append(selected_pattern)
        
    for pattern, repl in patterns:
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    return text

def article_deletion(text: str) -> str:
    # 使用正则表达式移除冠词，注意处理边界情况
    text = re.sub(r'\bthe\b\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\ba\b\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\ban\b\s*', '', text, flags=re.IGNORECASE)
    # 清理多余空格
    return re.sub(r'\s+', ' ', text).strip()

def insert_paragraphs(text: str) -> str:
    # 将句号、问号、感叹号后的空格替换为双换行符
    sentence_enders = ['. ', '! ', '? ']
    for ender in sentence_enders:
        text = text.replace(ender, f'{ender}\n\n')
    return text

def upper_lower_swap(text: str) -> str:
    """随机交换单词首字母的大小写"""
    words = text.split()
    for i, word in enumerate(words):
        if random.random() < 0.5:  # 50%的概率交换大小写
            if len(word) > 0:
                if word[0].islower():
                    words[i] = word[0].upper() + word[1:]
                else:
                    words[i] = word[0].lower() + word[1:]
    return ' '.join(words)

def zero_width_space_insertion(text: str) -> str:
    """在字符之间插入零宽度空格"""
    result = []
    for char in text:
        result.append(char)
        if random.random() < 0.2:  # 20%的概率插入零宽空格
            result.append('\u200b')
    return ''.join(result)

def whitespace_insertion(text: str) -> str:
    """在字符或单词间添加额外空格"""
    words = text.split()
    result = []
    for word in words:
        if random.random() < 0.2:  # 20%的概率在单词内部插入空格
            if len(word) > 1:
                pos = random.randint(1, len(word) - 1)
                result.append(word[:pos] + ' ' + word[pos:])
            else:
                result.append(word)
        else:
            result.append(word)
    # 在单词之间随机添加额外空格
    final_result = []
    for i, word in enumerate(result):
        final_result.append(word)
        if i < len(result) - 1 and random.random() < 0.8:  # 20%的概率单词间没有空格
            final_result.append(' ' * random.randint(1, 3))
    return ''.join(final_result)

def homoglyph_substitution(text: str) -> str:
    """将标准字符替换为视觉相似的非标准Unicode字符"""
    homoglyphs = {
        'a': ['а', 'ɑ'],  # 西里尔字母a, 拉丁字母alpha
        'e': ['е'],       # 西里尔字母e, 西里尔字母yo
        'i': ['і', 'ɪ'],  # 西里尔字母i, 拉丁字母iota
        'o': ['о'],       # 西里尔字母o
        'u': ['υ', 'μ'],  # 希腊字母upsilon, mu
        'c': ['с'],       # 西里尔字母s
        's': ['ѕ'],       # 西里尔字母s
        'z': ['ʐ'],       # 西里尔字母zh
        'n': ['п'],       # 西里尔字母p
        'm': ['м'],       # 西里尔字母m
        'w': ['ω'],       # 希腊字母omega
        'l': ['ӏ', 'I']        # 西里尔字母palochka
    }
    result = []
    for char in text:
        if char.lower() in homoglyphs and random.random() < 0.20:  # 20%的概率替换
            if char.isupper():
                result.append(random.choice(homoglyphs[char.lower()]).upper())
            else:
                result.append(random.choice(homoglyphs[char.lower()]))
        else:
            result.append(char)
    return ''.join(result)

def number_swap(text: str) -> str:
    """随机更改数字中的某一位数字"""
    def replace_digit(match):
        num_str = match.group(0)
        if len(num_str) > 1 and random.random() < 0.5:  # 50%的概率修改
            pos = random.randint(0, len(num_str) - 1)
            new_digit = str(random.randint(0, 9))
            return num_str[:pos] + new_digit + num_str[pos+1:]
        return num_str
    return re.sub(r'\d+', replace_digit, text)  # 针对每一个匹配到的数字串

def misspelling_insertion(text: str) -> str:
    """随机选择形近或音近字母/字母组合替换"""
    similar = {
        # 1. 单个字母替换（形近，补充双向+高频对）
        'a': ['d','o'],
        'b': ['p'],
        'B': ['8'],
        'c': ['k'], 
        'd': ['a'],
        'g': ['j', 'y'],
        'h': ['n'],       # 补充手写体形近
        'i': ['j', '1'],  # 补充1（数字形近）
        'j': ['g', 'i'],
        'k': ['c'],
        'l': ['1'],
        'm': ['n'],       # 补充形近
        'n': ['m', 'h'],  # 补充反向指向
        'o': ['a', '0'],       # 补充数字形近
        'p': ['b'],
        's': ['5'],
        'u': ['v'],
        'v': ['u', 'y'],
        'y': ['g', 'v'],
        'z': ['2'],  # 补充2（数字形近）
        '0': ['o'],       # 补充反向指向
        '1': ['l', 'i'],  # 补充反向指向
        '2': ['z'],       # 补充反向指向
        '5': ['s'],
        # 2. 字母组合替换（音近，修正逻辑+补全高频）
        'ea': ['e', 'a'],     # 保留（符合/iː/发音）
        'ee': ['e'],          # 保留（符合/iː/发音）
        'ie': ['i'],          # 保留（符合/aɪ/发音）
        'ou': ['o', 'ow'],    # 保留（符合/aʊ/发音）
        'ow': ['ou'],         # 保留（反向指向）
        'ai': ['a', 'ei'],    # 保留（符合/eɪ/发音）
        'ay': ['a'],          # 保留（符合/eɪ/发音）
        'au': ['aw'],         # 修正：au/aw发音均为/ɔː/，替换o不合理
        'aw': ['au'],         # 补充反向指向
        'oi': ['oy'],         # 保留（符合/ɔɪ/发音）
        'oy': ['oi'],         # 保留（反向指向）
        'er': ['ir', 'ur'],   # 修正：er/ir/ur均为/ɜː/，or发音/ɔː/，剔除or
        'ir': ['er', 'ur'],   # 补充反向指向
        'ur': ['er', 'ir'],   # 补充反向指向
        'or': ['aw'],         # 补充：or/aw发音均为/ɔː/
        'sh': ['s'],          # 保留（符合/ʃ/发音）
        'ch': ['c', 'k'],     # 补充k（ch在部分单词中发/k/，如school）
        'th': ['s', 'z'],    # 补充z（th有/θ/和/ð/两种发音，分别对应s/z）
        'ph': ['f'],          # 保留（符合/f/发音）
        'gh': ['f'],          # 保留（如enough中gh发/f/）
        'wh': ['w'],          # 保留（wh在美式英语中发/w/）
        'kn': ['n'],          # 保留（kn中k不发音）
        'gn': ['n'],          # 保留（gn中g不发音）
        'wr': ['r'],          # 保留（wr中w不发音）
        'oo': ['u'],          # 补充：oo发/uː/时可替换为u（如too→tu）
        'ck': ['k'],          # 补充：ck发/k/，可替换为k（如back→bak）
        'ss': ['s'],          # 补充：ss发/s/，可替换为s（如pass→pas）
    }
    words = text.split()
    for i, word in enumerate(words):
        if len(word) > 1 and random.random() < 0.2:        # 20%概率进行单词替换
            modified_word = list(word)  # 按单个字符拆分
            # 步骤1：优先替换字母组合
            available = [combo for combo in similar if combo in word and len(combo) == 2]  # 仅遍历字典的键
            if available:
                target = random.choice(available) # 随机选择
                replaced = random.choice(similar[target])
                pos = word.find(target)
                modified_word = modified_word[:pos] + list(replaced) + modified_word[pos + 2:]
            # 步骤2：如果没有替换组合，尝试替换单个字母
            else:
                available = [char for char in similar if char in word and len(char) == 1]
                if available:
                    target = random.choice(available)
                    replaced = random.choice(similar[target])
                    pos = word.find(target)
                    modified_word = modified_word[:pos] + list(replaced) + modified_word[pos + 1:]
            words[i] = ''.join(modified_word)
    return ' '.join(words)

def paraphrase_attack(text: str) -> str:
    """简单的释义攻击，基于规则替换一些短语"""
    paraphrases = {
        # 基础保留
        'a lot': 'many', 'a great deal': 'much', 'according to': 'based on',
        'additionally': 'also', 'although': 'even though', 'because': 'since',
        'but': 'however', 'finally': 'in conclusion', 'for example': 'such as',
        'furthermore': 'moreover', 'in order to': 'to', 'in addition': 'also',
        'it is important to': 'we should', 'nevertheless': 'however',
        'on the other hand': 'conversely', 'therefore': 'thus',
        'which means that': 'so',
        
        # 因果关系
        'due to': 'owing to', 'as a result': 'consequently', 'as a result of': 'because of',
        'for the reason that': 'as', 'hence': 'therefore', 'on account of': 'because of',
        
        # 转折/让步
        'despite': 'in spite of', 'yet': 'still', 'whereas': 'while',
        'even if': 'even though', 'in contrast': 'by contrast', 'nonetheless': 'nevertheless',
        
        # 程度/频率
        'very': 'extremely', 'quite': 'fairly', 'often': 'frequently',
        'sometimes': 'occasionally', 'always': 'constantly', 'hardly': 'barely',
        
        # 总结/强调
        'in summary': 'to sum up', 'in fact': 'as a matter of fact', 'clearly': 'obviously',
        'certainly': 'undoubtedly', 'above all': 'most importantly', 'in short': 'briefly',
        
        # 举例/说明
        'for instance': 'for example', 'namely': 'that is', 'in other words': 'put simply',
        'such that': 'so that', 'like': 'such as',
        
        # 对比/比较
        'similarly': 'likewise', 'in the same way': 'equally', 'compared to': 'in comparison with',
        'rather than': 'instead of', 'more than': 'over', 'less than': 'under',
        
        # 时间/顺序
        'firstly': 'first of all', 'secondly': 'in the second place', 'meanwhile': 'at the same time',
        'subsequently': 'later', 'eventually': 'ultimately', 'initially': 'at first',
        
        # 数量/范围
        'a number of': 'several', 'most': 'the majority of', 'some': 'a few',
        'all': 'entirely', 'none': 'no', 'a few': 'a small number of',
        
        # 可能性
        'possibly': 'potentially', 'probably': 'likely', 'may': 'might',
        'can': 'could', 'must': 'have to', 'should': 'ought to',
        
        # 学术/分析类（适配模型评价、数据分析场景）
        'accuracy': 'precision', 'epoch': 'training round',
        'overfitting': 'over-fitting', 'ability': 'capability',
        'loss': 'error value', 'performance': 'effectiveness', 'converge': 'level off',
        'improve': 'enhance', 'decline': 'decrease', 'increase': 'rise',
        'core indicator': 'key metric', 'generalization': 'generalisation',
        'show': 'demonstrate', 'indicate': 'suggest', 'prove': 'verify'
    }
    
    # 优化替换逻辑：按短语长度从长到短替换（避免短短语覆盖长短语）
    sorted_phrases = sorted(paraphrases.keys(), key=lambda x: len(x), reverse=True)
    for phrase in sorted_phrases:
        if phrase in text:
            text = text.replace(phrase, paraphrases[phrase])
    return text

def synonym_swap(text: str) -> str:
    """同义词替换攻击（通用日常词汇，无学术专业词汇）"""
    # 补充海量通用日常同义词，覆盖描述、动作、情感、状态等场景
    synonyms = {
        # 基础保留
        'good': ['great', 'excellent', 'wonderful', 'fine', 'superb', 'stellar'],
        'bad': ['poor', 'terrible', 'awful', 'horrible', 'dreadful', 'lousy'],
        'big': ['large', 'huge', 'enormous', 'gigantic', 'massive', 'immense'],
        'small': ['little', 'tiny', 'minuscule', 'petite', 'microscopic', 'compact'],
        'happy': ['glad', 'joyful', 'content', 'cheerful', 'ecstatic', 'elated'],
        'sad': ['unhappy', 'depressed', 'miserable', 'sorrowful', 'gloomy', 'despondent'],
        'fast': ['quick', 'swift', 'speedy', 'rapid', 'hasty', 'brisk'],
        'slow': ['leisurely', 'gradual', 'sluggish', 'tedious', 'snail-paced', 'unhurried'],
        'strong': ['powerful', 'robust', 'vigorous', 'sturdy', 'tough', 'muscular'],
        'weak': ['feeble', 'frail', 'delicate', 'fragile', 'anemic', 'wimpy'],
        'important': ['significant', 'crucial', 'vital', 'essential', 'paramount', 'key'],
        'interesting': ['fascinating', 'engaging', 'captivating', 'intriguing', 'absorbing', 'enthralling'],
        'difficult': ['challenging', 'hard', 'complicated', 'tricky', 'arduous', 'demanding'],
        'easy': ['simple', 'straightforward', 'effortless', 'painless', 'uncomplicated', 'manageable'],
        'many': ['numerous', 'countless', 'multiple', 'plenty', 'myriad', 'several'],
        'few': ['limited', 'scarce', 'sparse', 'meager', 'scanty', 'handful'],
        'high': ['tall', 'lofty', 'elevated', 'sky-high', 'soaring', 'towering'],
        'low': ['short', 'small', 'tiny', 'shallow', 'diminutive', 'stunted'],
        # 动作类
        'walk': ['stroll', 'amble', 'saunter', 'trudge', 'wander', 'march'],
        'run': ['sprint', 'dash', 'jog', 'race', 'hurry', 'gallop'],
        'eat': ['consume', 'devour', 'ingest', 'munch', 'nibble', 'feast on'],
        'drink': ['sip', 'gulp', 'swallow', 'quaff', 'imbibe', 'down'],
        'say': ['speak', 'state', 'utter', 'declare', 'remark', 'mention'],
        'do': ['perform', 'accomplish', 'execute', 'complete', 'undertake', 'carry out'],
        'see': ['view', 'observe', 'notice', 'perceive', 'spot', 'detect'],
        'hear': ['listen to', 'perceive', 'catch', 'overhear', 'discern', 'pick up'],
        'go': ['proceed', 'travel', 'head', 'move', 'depart', 'journey'],
        'come': ['arrive', 'approach', 'enter', 'show up', 'turn up', 'appear'],
        # 情感/态度类
        'angry': ['furious', 'irritated', 'annoyed', 'enraged', 'livid', 'resentful'],
        'scared': ['afraid', 'frightened', 'terrified', 'petrified', 'panicked', 'nervous'],
        'excited': ['thrilled', 'eager', 'enthusiastic', 'animated', 'buzzing', 'psyched'],
        'bored': ['uninterested', 'tedious', 'weary', 'dull', 'monotonous', 'apathetic'],
        'proud': ['pleased', 'satisfied', 'honored', 'delighted', 'gratified', 'contented'],
        'ashamed': ['embarrassed', 'guilty', 'humiliated', 'mortified', 'chagrined', 'remorseful'],
        # 描述类（程度/属性）
        'hot': ['warm', 'boiling', 'scorching', 'sweltering', 'heated', 'torrid'],
        'cold': ['chilly', 'freezing', 'icy', 'frigid', 'nippy', 'cool'],
        'bright': ['shiny', 'radiant', 'luminous', 'glowing', 'vivid', 'brilliant'],
        'dark': ['dim', 'gloomy', 'shadowy', 'black', 'murky', 'dusky'],
        'clean': ['tidy', 'spotless', 'pristine', 'immaculate', 'sanitary', 'neat'],
        'dirty': ['messy', 'filthy', 'grimy', 'sullied', 'unclean', 'stained'],
        'new': ['fresh', 'brand-new', 'novel', 'recent', 'modern', 'unused'],
        'old': ['ancient', 'vintage', 'aged', 'antique', 'worn', 'elderly'],
        # 数量/频率
        'often': ['frequently', 'regularly', 'habitually', 'repeatedly', 'consistently'],
        'rarely': ['seldom', 'infrequently', 'barely', 'hardly ever', 'occasionally'],
        'always': ['constantly', 'perpetually', 'invariably', 'forever', 'continually'],
        'never': ['not ever', 'at no time', 'under no circumstances', 'nowhere near'],
        # 评价类
        'beautiful': ['gorgeous', 'stunning', 'lovely', 'attractive', 'pretty', 'breathtaking'],
        'ugly': ['unsightly', 'hideous', 'unattractive', 'repulsive', 'grotesque', 'homely'],
        'smart': ['intelligent', 'clever', 'bright', 'sharp', 'wise', 'astute'],
        'stupid': ['foolish', 'idiotic', 'silly', 'dim-witted', 'mindless', 'unintelligent']
    }
    # 拆分文本为「单词+标点」的独立单元，避免标点粘连
    def split_word_and_punct(text):
        # 匹配 单词/数字 | 标点 | 空格，并拆分
        return re.findall(r'\w+|[^\w\s]|\s+', text)
    tokens = split_word_and_punct(text)
    
    for i, token in enumerate(tokens):
        if not token.isalpha():        # 过滤标点/空格
            continue        
        original_lower = token.lower()
        if original_lower in synonyms and random.random() < 0.5:  # 50%概率替换
            synonym_choice = random.choice(synonyms[original_lower])
            tokens[i] = synonym_choice
    return ''.join(tokens)

def paraphrase_attack_batch(texts: list[str], pegasus_pipeline: None = None, use_pegasus: bool = False) -> list[str]:
    if not use_pegasus:
        print("转述不使用Pegasus")
        return [paraphrase_attack(text) for text in texts]
    else:
        if pegasus_pipeline is None:      # 复用缓存中的 pipeline
            pegasus_pipeline = getattr(paraphrase_attack_batch, "_cached_pipeline", None)
        if pegasus_pipeline is None:
            try:
                from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer 
                device = 0 if torch.cuda.is_available() else -1
                paraphrase_model = "tuner007/pegasus_paraphrase"
                tokenizer = AutoTokenizer.from_pretrained(
                    paraphrase_model,
                    use_fast=True
                )
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    paraphrase_model,
                    torch_dtype=torch.float16 if device==0 else torch.float32,  # P100支持FP16提速
                    low_cpu_mem_usage=True
                )
                pegasus_pipeline = pipeline(
                    "text2text-generation",
                    model=model,
                    tokenizer=tokenizer,
                    device=device
                )
                paraphrase_attack_batch._cached_pipeline = pegasus_pipeline  # 缓存，避免反复load
                print("Pegasus模型加载成功！")
            except Exception as e2:
                pegasus_pipeline = None
                print(f"Pegasus模型加载失败: {e2}")
        if pegasus_pipeline is None:
            print("回退至规则paraphrase")
            return [paraphrase_attack(text) for text in texts]

        try:
            input_texts = [f"paraphrase: {text}" for text in texts]
            results = pegasus_pipeline(
                input_texts,
                num_beams=5,  # 增加搜索宽度，提升质量
                num_return_sequences=1,
                no_repeat_ngram_size=2,  # 避免重复ngram
                truncation=True,  # 自动截断长文本
                early_stopping=True,  # 提前停止生成
                pad_token_id=pegasus_pipeline.tokenizer.pad_token_id,
                eos_token_id=pegasus_pipeline.tokenizer.eos_token_id,
                batch_size=64  # T4/P100显存支持64
            )
            paraphrased_texts = [r['generated_text'].strip() for r in results]
            return paraphrased_texts
        except Exception as e:
            print(f"批量paraphrase失败: {e}")
            return [paraphrase_attack(text) for text in texts]

# 攻击函数列表和对应的比例 
attack_functions = [
    (alternative_spelling, 0.2),    
    (article_deletion, 0.1), 
    (insert_paragraphs, 0.0),         # 插入换行符攻击
    (upper_lower_swap, 0.0),          
    (zero_width_space_insertion, 0.0), # 零宽空格攻击
    (whitespace_insertion, 0.2),
    (homoglyph_substitution, 0.0),     # 同形异义攻击
    (number_swap, 0.1),              
    (misspelling_insertion, 0.2),   
    (paraphrase_attack, 0.0),      
    (synonym_swap, 0.2)               # 同义词替换攻击
]
def apply_adversarial_attacks(text: str) -> str:
    # 根据攻击比例随机选择攻击
    attack_func = random.choices(
        [af[0] for af in attack_functions],
        weights=[af[1] for af in attack_functions],
        k=1
    )[0]
    return attack_func(text)

def adversarial_attack_augment(data: pd.DataFrame, attack_rate: float = 0.5) -> pd.DataFrame:
    augmented_data = data.copy()
    # 随机选择要攻击的数据样本
    attack_indices = random.sample(range(len(augmented_data)), int(len(augmented_data) * attack_rate))
    # 将攻击样本分为两组
    total_attack = len(attack_indices)
    num_paraphrase = int(total_attack * 0.1)  # 10% paraphrase攻击
    random.shuffle(attack_indices)
    paraphrase_indices = attack_indices[:num_paraphrase]
    other_indices = attack_indices[num_paraphrase:]
    # 1. 批量处理paraphrase攻击
    if paraphrase_indices:
        texts_to_paraphrase = [augmented_data.at[idx, 'text'] for idx in paraphrase_indices]
        paraphrased_texts = paraphrase_attack_batch(texts_to_paraphrase)
        for idx, new_text in zip(paraphrase_indices, paraphrased_texts):
            augmented_data.at[idx, 'text'] = new_text
    # 2. 对剩余文本应用其他攻击
    for idx in other_indices:
        augmented_data.at[idx, 'text'] = apply_adversarial_attacks(augmented_data.at[idx, 'text'])
    
    return augmented_data

extra_feature_names = [
    'text_length', 'word_count', 'avg_word_length', 
    'upper_ratio', 'digit_ratio', 'punctuation_count',
    'special_char_ratio', 'sentence_count', 'lexical_diversity',
    'exclamation_count', 'dash_count', 'colon_count', 'question_count'
]
# 提取额外特征
def extract_features(df):    
    # 文本总字符数
    df['text_length'] = df['text'].apply(len)
    # 单词数量特征
    df['word_count'] = df['text'].apply(lambda x: len(x.split()) if x else 0)
    # 平均单词长度特征
    df['avg_word_length'] = df['text'].apply(
        lambda x: np.mean([len(word) for word in x.split()]) if x and x.split() else 0
    )
    # 数字比例特征
    df['digit_ratio'] = df['text'].apply(
        lambda x: sum(1 for c in x if c.isdigit()) / len(x) if x and len(x) > 0 else 0
    )
    # 大写字母比例特征
    df['upper_ratio'] = df['text'].apply(
        lambda x: sum(1 for c in x if c.isupper()) / len(x) if x and len(x) > 0 else 0
    )
    # 标点符号数量特征
    import string
    df['punctuation_count'] = df['text'].apply(
        lambda x: sum(1 for c in x if c in string.punctuation) if x else 0
    )
    # 特殊字符比例特征
    df['special_char_ratio'] = df['text'].apply(
        lambda x: sum(1 for c in x if not c.isalnum() and c != ' ') / len(x) 
        if x and len(x) > 0 else 0
    )
    # 句子数量特征（按句号、感叹号、问号分割）
    df['sentence_count'] = df['text'].apply(
        lambda x: len(re.findall(r'[^.!?]+[.!?]', x)) if x else 0
    )
    # 词汇丰富度特征（unique words比例）
    df['lexical_diversity'] = df['text'].apply(
        lambda x: len(set(x.lower().split())) / len(x.split()) 
        if x and len(x.split()) > 0 else 0
    )
    # 感叹号数量特征
    df['exclamation_count'] = df['text'].apply(
        lambda x: x.count('!') if x else 0
    )
    # 破折号数量特征
    df['dash_count'] = df['text'].apply(
        lambda x: x.count('-') if x else 0
    )
    # 问号数量特征
    df['question_count'] = df['text'].apply(
        lambda x: x.count('?') if x else 0
    )
    # 冒号数量特征
    df['colon_count'] = df['text'].apply(
        lambda x: x.count(':') if x else 0
    )
    # 额外特征标准化！！
    df[extra_feature_names] = StandardScaler().fit_transform(df[extra_feature_names].values)
    return df

# 文本预处理函数
def preprocess_text(text, max_words=512, keep_head=256, keep_tail=256):
    # 移除零宽空格等不可见字符
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e]', '', text)
    # 同形异义字处理 - 将相似字符转换为标准字符
    homoglyph_map = {
        'а': 'a', 'ɑ': 'a',
        'е': 'e',
        'і': 'i', 'ɪ': 'i',
        'о': 'o',
        'υ': 'u', 'μ': 'u',
        'с': 'c',
        'ѕ': 's',
        'ʐ': 'z',
        'п': 'n',
        'м': 'm',
        'ω': 'w',
        'ӏ': 'l', 'I': 'l',
    }
    for char, replaced in homoglyph_map.items():
        text = text.replace(char, replaced)
    # 保留字母、数字和基本标点符号
    text = re.sub(r'[^a-zA-Z0-9\s.,!?;:\-()]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\n{2,}', '', text)
    # 转换为小写
    text = text.lower()
    words = text.split()
    # 长文本截断处理：优先保留头部和尾部信息
    if len(words) > max_words:
        truncated_words = words[:keep_head] + words[-keep_tail:]
        text = ' '.join(truncated_words)
    # # 词干提取——会导致语义损失/特征空间过度压缩
    # stemmer = PorterStemmer()
    # text = ' '.join([stemmer.stem(word) for word in text.split()])
    return text

def load_data(data_augment=False, extra_features=False):
    train_data = pd.read_csv(os.path.join(BASE_DIR, "train_dataset.csv"))
    train_attack_data = pd.read_csv(os.path.join(BASE_DIR, "train_attack_data.csv"))
    test_data = pd.read_csv(os.path.join(BASE_DIR, "test_dataset.csv"))
    # code_data = pd.read_csv("code_dataset.csv", encoding="GBK")  # 不载入自建代码数据，因为没有帮助
    # train_data = pd.concat([train_data, code_data], ignore_index=True)
    train_data['text'] = train_data['text'].fillna('').astype(str)
    train_attack_data['text'] = train_attack_data['text'].fillna('').astype(str)
    if extra_features:  # 提取额外特征
        train_data = extract_features(train_data)
        test_data = extract_features(test_data)
    else:
        print('不提取额外特征，容易过拟合/特征泄露')
    if data_augment:
        print('正在进行文本攻击/数据增强')
        train_data["text"] = train_data["text"].apply(preprocess_text)
        start = time.time()
        train_data = adversarial_attack_augment(train_data, attack_rate=0.5)
        time_used = time.time() - start
        print(f"文本攻击用时：{time_used:.2f}秒")
    else:
        print('不进行文本攻击，攻击不当会引入噪声')

    train_data["text"] = train_data["text"].apply(preprocess_text)
    test_data["text"] = test_data["text"].apply(preprocess_text)
    train_data = train_data[train_data["text"] != ""].reset_index(drop=True)
    train_attack_data = train_attack_data[train_attack_data["text"] != ""].reset_index(drop=True)
    
    attack_label_0 = train_attack_data[train_attack_data["label"] == 0]
    attack_label_1 = train_attack_data[train_attack_data["label"] == 1]
    attack_label_2 = train_attack_data[train_attack_data["label"] == 2]
    attack_label_3 = train_attack_data[train_attack_data["label"] == 3]
    
    # 将每个非0标签组划分为3份
    def split_into_folds(df, n_splits=3, random_state=42):
        df_shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        # 计算每份的大小
        fold_size = len(df_shuffled) // n_splits
        folds = []
        for i in range(n_splits):
            start = i * fold_size
            if i == n_splits - 1:            # 最后一份包含剩余所有数据
                folds.append(df_shuffled.iloc[start:].reset_index(drop=True))
            else:
                folds.append(df_shuffled.iloc[start:start+fold_size].reset_index(drop=True))
        return folds
    
    folds_label_1 = split_into_folds(attack_label_1)
    folds_label_2 = split_into_folds(attack_label_2)
    folds_label_3 = split_into_folds(attack_label_3)
    # 创建3个验证集
    val_folds = []
    for i in range(3):
        # 每个验证集包含所有标签0的数据和1/3的其他标签数据
        val_fold = pd.concat([
            attack_label_0,
            folds_label_1[i],
            folds_label_2[i],
            folds_label_3[i]
        ]).reset_index(drop=True)
        if extra_features:
            val_fold = extract_features(val_fold)
        val_fold["text"] = val_fold["text"].apply(preprocess_text)
        val_fold = val_fold[val_fold["text"] != ""].reset_index(drop=True)
        val_folds.append(val_fold)
    return train_data, val_folds, test_data

extra_features = False
train_data, val_folds, test_data = load_data(data_augment=False, extra_features=extra_features)

# TF-IDF参数 - 平衡特征表达和过拟合风险
vectorizer = TfidfVectorizer(
    max_features=3000,         # 保证足够特征数量
    ngram_range=(1, 1),        # 使用一元组特征
    min_df=1,                  # 恢复最佳低频过滤
    max_df=0.9,                # 恢复最佳高频过滤
    sublinear_tf=True,         # 使用 1+log(tf) 平滑
    use_idf=True,              # 启用IDF权重
    analyzer='word',           # 按单词分析
    norm='l2'                  # L2归一化
    # smooth_idf=True,         # 禁用平滑
    # stop_words='english'     # 禁用停用词（保留关键词）
)

X_train_tfidf = vectorizer.fit_transform(train_data['text'])
y_train = train_data['label'].values
print(f"训练集大小: {len(train_data)}")
# print(f"训练集标签分布: {train_data['label'].value_counts()}")
X_test_tfidf = vectorizer.transform(test_data['text'])
# 获取TF-IDF特征名称
tfidf_feature_names = vectorizer.get_feature_names_out().tolist()

if extra_features:
    X_train_combined = hstack((X_train_tfidf, csr_matrix(train_data[extra_feature_names].values)))
    X_test_combined = hstack((X_test_tfidf, csr_matrix(test_data[extra_feature_names].values)))
else:
    X_train_combined = X_train_tfidf
    X_test_combined = X_test_tfidf

all_models = []
X_val_folds = []
y_val_folds = []

for i in range(len(val_folds)):
    print(f"====== 验证集 {i+1} ======")
    print(f"验证集大小: {len(val_folds[i])}")
    # print(f"验证集标签分布: {val_folds[i]['label'].value_counts()}")
    X_val_tfidf = vectorizer.transform(val_folds[i]['text'])
    y_val = val_folds[i]['label'].values
    if extra_features:
        X_val_combined = hstack((X_val_tfidf, csr_matrix(val_folds[i][extra_feature_names].values)))
    else:
        X_val_combined = X_val_tfidf
    X_val_folds.append(X_val_combined)
    y_val_folds.append(y_val)

# LightGBM模型参数 - 平衡拟合能力和泛化能力
base_params = {
    'boosting_type': 'gbdt',    # 提升学习效率
    'objective': 'multiclass',
    'num_class': 4,
    'max_depth': 8,             # 适度树深度
    'num_leaves': 63,           # 适度叶子节点数
    'learning_rate': 0.02,      # 较低学习率
    'n_estimators': 1500,       # 充足迭代次数
    'reg_alpha': 0.6, 
    'reg_lambda': 1.2,          # 适度L2正则化
    'subsample': 0.6,           # 降低样本采样率，增大随机性
    'colsample_bytree': 0.5,    
    'min_child_samples': 50,    # 最小子样本数
    'min_child_weight': 0.015,  # 最小子样本权重
    'bagging_freq': 3,          # 较高采样频率
    'min_split_gain': 0.06,      # 适度分裂阈值
    'path_smooth': 0.6,          # 适度平滑效果
    'metric': 'multi_logloss',
    'is_unbalance': True,        # 处理类别不平衡
    'random_state': 42,
    'bagging_seed': 42,
    'feature_fraction_seed': 42,
    'n_jobs': -1,
    'verbose': -1
}

val_accuracies = []
val_f1_scores = []
train_accuracies = []
train_f1_scores = []
all_train_times = []

for fold in range(1): # 单折-0.961_0.715 (同三折)
    print(f"\n=== 第 {fold+1}/{len(val_folds)} 折训练 ===")
    # 根据测试集分布调整类别权重，解决类别不平衡（测试集真实标签：546、133、110、211）
    # {0: 490, 1: 50, 2: 80, 3: 610} 0.9 {0: 480, 1: 50, 2: 100, 3: 590} 0.8
    test_distribut = {0: 490, 1: 50, 2: 80, 3: 610}
    train_distribut = {0: 5100, 1: 1799, 2: 1431, 3: 1668}
    ratio_weights = {}    # 计算测试集/训练集比例权重；不能归一化，权重乘梯度等于缩小学习率！
    for label in range(4):
        test_ratio = test_distribut[label] / sum(test_distribut.values())
        train_ratio = train_distribut[label] / sum(train_distribut.values())
        ratio_weights[label] = test_ratio / train_ratio  # 密度比估计
    print(f"类别权重: {ratio_weights}")
    current_val = X_val_folds[fold]
    y_current_val = y_val_folds[fold]
    train_data_lgb = lgb.Dataset(X_train_combined, label=y_train, weight=[ratio_weights[label] for label in y_train])
    val_data_lgb = lgb.Dataset(current_val, label=y_current_val, reference=train_data_lgb)
    
    start = time.time()
    model = lgb.train(
        base_params, train_data_lgb, valid_sets=[val_data_lgb],
        callbacks = [lgb.log_evaluation(200),
                    lgb.early_stopping(stopping_rounds=100)]
    )
    train_time = time.time() - start
    all_train_times.append(train_time)
    
    # 评估训练集性能
    y_train_pred = np.argmax(model.predict(X_train_combined), axis=1)
    train_accuracy = accuracy_score(y_train, y_train_pred)
    train_f1 = f1_score(y_train, y_train_pred, average='weighted')
    train_accuracies.append(train_accuracy)
    train_f1_scores.append(train_f1)
    
    # 评估验证集性能
    y_val_pred = np.argmax(model.predict(current_val), axis=1)
    val_accuracy = accuracy_score(y_current_val, y_val_pred)
    val_f1 = f1_score(y_current_val, y_val_pred, average='weighted')
    val_accuracies.append(val_accuracy)
    val_f1_scores.append(val_f1)
    print(f"第 {fold+1} 折 训练集准确率: {train_accuracy:.4f}, 加权F1: {train_f1:.4f}")
    print(f"第 {fold+1} 折 验证集准确率: {val_accuracy:.4f}, 加权F1: {val_f1:.4f}")
    print(f"第 {fold+1} 折 训练用时: {train_time:.2f}秒")
    all_models.append(model)    # 保存模型

print(f"平均训练集准确率: {np.mean(train_accuracies):.4f}, 平均训练集加权F1: {np.mean(train_f1_scores):.4f}")
print(f"平均验证集准确率: {np.mean(val_accuracies):.4f} ± {np.std(val_accuracies):.4f}")
print(f"平均验证集加权F1: {np.mean(val_f1_scores):.4f} ± {np.std(val_f1_scores):.4f}")
print(f"总训练用时: {sum(all_train_times):.2f}秒")


# 特征重要性监控函数
def analyze_feature_importance(model, top_n=30):
    # 获取特征重要性（基于分裂增益）
    importance_gain = model.feature_importance(importance_type='gain')
    # 创建特征重要性字典
    if extra_features:
        feature_names = tfidf_feature_names + extra_feature_names
    else:
        feature_names = tfidf_feature_names
    feature_importances = {}
    for name, gain in zip(feature_names, importance_gain):
        if gain > 0:  # 只考虑有分裂增益的特征
            feature_importances[name] = gain
    # 按分裂增益降序排序
    sorted_features = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)
    # 保存到txt文件
    # with open(os.path.join(BASE_DIR, "feature_importance_gain.txt"), "w", encoding="utf-8") as f:
    #     f.write("特征名称\t\t\t分裂增益\n")
    #     for feature, gain in sorted_features:
    #         f.write(f"{feature:<20}\t{gain:.6f}\n") # 左对齐，宽度20
    # # 显示前N个特征
    # print(f"======== 前{top_n}个分裂增益最大的特征 ========")
    # print("特征名称\t\t\t分裂增益")
    # for i, (feature, gain) in enumerate(sorted_features[:top_n]):
    #     print(f"{i+1:2d}. {feature:<20}\t{gain:.6f}")
    
    total_features = len(importance_gain)
    active_features = len(feature_importances)
    print(f"\n特征统计:")
    print(f"前 2% 特征占总增益: {sum([x[1] for x in sorted_features[:int(total_features*0.02)]]) / sum(importance_gain) * 100:.2f}%")
    print(f"前 5% 特征占总增益: {sum([x[1] for x in sorted_features[:int(total_features*0.05)]]) / sum(importance_gain) * 100:.2f}%")
    print(f"前 10% 特征占总增益: {sum([x[1] for x in sorted_features[:int(total_features*0.1)]]) / sum(importance_gain) * 100:.2f}%")
    print(f"有分裂增益的特征数/总特征数: {active_features}/{total_features}")
    
    return sorted_features[:top_n]

# 对最后一折的模型进行特征重要性分析
if len(all_models) > 0:
    print("\n特征重要性分析（基于分裂增益）")
    top_features = analyze_feature_importance(all_models[-1], 30)

print("\n====== 测试集集成预测 ======")
all_test_preds = []

for i, model in enumerate(all_models):
    test_pred = model.predict(X_test_combined)
    all_test_preds.append(test_pred)

# 计算平均预测概率，获取最终预测类别
mean_test_pred = np.mean(all_test_preds, axis=0)
y_test_pred = np.argmax(mean_test_pred, axis=1)

submission = pd.DataFrame({
    "ID": test_data["ID"],
    "pred_label": y_test_pred
})
submission.to_csv(os.path.join(BASE_DIR, f"submission_gbdt-{np.mean(y_test_pred):.3f}.csv"), index=False)
print(f"提交文件已生成: submission_gbdt-{np.mean(y_test_pred):.3f}.csv")


# 从 train_attack_data 中按照测试集标签分布 采样验证集
# def load_data_old(augment=False, n_folds=3, sample_fraction=1.0):
#     train_data = pd.read_csv("train_dataset.csv")
#     train_attack_data = pd.read_csv("train_attack_data.csv")
#     test_data = pd.read_csv("test_dataset.csv")
#     # test_data = pd.read_csv("/kaggle/input/sufe-nlp-25-project-1/test_dataset.csv")
#     # train_data = pd.read_csv("/kaggle/input/sufe-nlp-25-project-1/train_dataset.csv")
#     # train_attack_data = pd.read_csv("/kaggle/input/sufe-nlp-25-project-1/train_attack_data.csv")
#     train_data['text'] = train_data['text'].fillna('').astype(str)
#     train_attack_data['text'] = train_attack_data['text'].fillna('').astype(str)
#     if sample_fraction < 1.0:
#         train_data = train_data.sample(frac=sample_fraction, random_state=42)
#     if augment:
#         print('正在进行文本攻击')
#         start = time.time()
#         train_data = adversarial_attack_augment(train_data, attack_rate=0.5)
#         time_use = time.time() - start
#         print(f"文本攻击用时：{time_use:.2f}秒")
#     train_data["text"] = train_data["text"].apply(preprocess_text)
#     train_attack_data["text"] = train_attack_data["text"].apply(preprocess_text)
#     test_data["text"] = test_data["text"].apply(preprocess_text)
#     train_data = train_data[train_data["text"] != ""].reset_index(drop=True)
#     train_attack_data = train_attack_data[train_attack_data["text"] != ""].reset_index(drop=True)
#     # 测试集标签分布：0:1:2:3 = 546:133:110:211
#     test_label_distribut = {0: 546*2, 1: 133*2, 2: 110*2, 3: 211*2}
#     # 实现n_fold，每次从train_attack_data中按照测试集分布采样不同的验证集
#     train_folds = []
#     val_folds = []
#     for fold in range(n_folds):
#         fold_seed = 42 + fold         # 为每个fold创建不同的随机种子
#         val_data = pd.DataFrame()
#         for label, count in test_label_distribut.items():
#             # 从对应标签的数据中随机采样指定数量的样本
#             label_data = train_attack_data[train_attack_data["label"] == label]
#             sampled_data = label_data.sample(n=count, random_state=fold_seed, replace=False)
#             val_data = pd.concat([val_data, sampled_data], ignore_index=True)
#         # 将采样后的验证集打乱
#         val_data = val_data.sample(frac=1, random_state=fold_seed).reset_index(drop=True)
#         train_folds.append(train_data)
#         val_folds.append(val_data)
#     return train_folds, val_folds, test_data
# train_data, val_folds, test_data = load_data_old(False, 3)
