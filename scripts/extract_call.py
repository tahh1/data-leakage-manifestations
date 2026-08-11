import os
import json
import ast
from collections import Counter
from typing import Dict, List, Set


# =========================
# USER CONFIGURATION
# =========================

NOTEBOOK_DIR = "./Data/files"#"API test"#"one_per_file_sample"#"API test"#"one_per_file_sample" #"API test"#

# Known potentially leaky APIs (fully qualified)
LEAKY_APIS = {

    # =========================================================
    # Scaling
    # =========================================================
    # Instance-based
    "instance.method() sklearn.preprocessing.StandardScaler.fit": "scaling",
    "instance.method() sklearn.preprocessing.StandardScaler.transform": "scaling",
    "instance.method() sklearn.preprocessing.StandardScaler.fit_transform": "scaling",

    "instance.method() sklearn.preprocessing.MinMaxScaler.fit": "scaling",
    "instance.method() sklearn.preprocessing.MinMaxScaler.transform": "scaling",
    "instance.method() sklearn.preprocessing.MinMaxScaler.fit_transform": "scaling",

    "instance.method() sklearn.preprocessing.RobustScaler.fit": "scaling",
    "instance.method() sklearn.preprocessing.RobustScaler.transform": "scaling",
    "instance.method() sklearn.preprocessing.RobustScaler.fit_transform": "scaling",

    # Inline instantiation
    "inline.instance.method() sklearn.preprocessing.StandardScaler.fit": "scaling",
    "inline.instance.method() sklearn.preprocessing.StandardScaler.fit_transform": "scaling",
    "inline.instance.method() sklearn.preprocessing.MinMaxScaler.fit": "scaling",
    "inline.instance.method() sklearn.preprocessing.MinMaxScaler.fit_transform": "scaling",
    "inline.instance.method() sklearn.preprocessing.RobustScaler.fit_transform": "scaling",

    # Module-level
    "module.function() sklearn.preprocessing.scale": "scaling",


    # =========================================================
    # Encoding
    # =========================================================
    # Instance-based
    "instance.method() sklearn.preprocessing.OneHotEncoder.fit": "encoding",
    "instance.method() sklearn.preprocessing.OneHotEncoder.fit_transform": "encoding",

    "instance.method() sklearn.preprocessing.LabelEncoder.fit": "encoding",
    "instance.method() sklearn.preprocessing.LabelEncoder.transform": "encoding",
    "instance.method() sklearn.preprocessing.LabelEncoder.fit_transform": "encoding",

    "instance.method() sklearn.preprocessing.OrdinalEncoder.fit_transform": "encoding",

    # Inline instantiation
    "inline.instance.method() sklearn.preprocessing.OneHotEncoder.fit": "encoding",
    "inline.instance.method() sklearn.preprocessing.OneHotEncoder.fit_transform": "encoding",
    "inline.instance.method() sklearn.preprocessing.LabelEncoder.fit_transform": "encoding",

    # Pandas / ambiguous
    "module.function() pandas.get_dummies": "encoding",
    "module.function() Unknown.get_dummies": "encoding",
    "module.function() Any.get_dummies": "encoding",

    "instance.method() category_encoders.CountEncoder": "encoding",
    "instance.method() category_encoders.TargetEncoder": "encoding",


    # =========================================================
    # Imputation
    # =========================================================
    # sklearn
    "instance.method() sklearn.impute.SimpleImputer.fit": "imputation",
    "instance.method() sklearn.impute.SimpleImputer.transform": "imputation",
    "instance.method() sklearn.impute.SimpleImputer.fit_transform": "imputation",

    "inline.instance.method() sklearn.impute.SimpleImputer.fit_transform": "imputation",

    "instance.method() sklearn.impute.IterativeImputer.fit_transform": "imputation",
    "instance.method() sklearn.impute.IterativeImputer.transform": "imputation",

    "instance.method() sklearn.impute.KNNImputer.fit_transform": "imputation",
    "inline.instance.method() sklearn.impute.KNNImputer.fit_transform": "imputation",

    # pandas – variable-level
    "Variable.method() pandas.DataFrame.fillna": "imputation",
    "Variable.method() pandas.DataFrame.replace": "imputation",
    "Variable.method() Unknown.fillna": "imputation",
    "Variable.method() Unknown.replace": "imputation",
    "Variable.method() Any.fillna": "imputation",
    "Variable.method() Any.replace": "imputation",

    # pandas – column-level
    "attribute/subscript pandas.DataFrame.fillna": "imputation",
    "attribute/subscript pandas.DataFrame.replace": "imputation",
    "attribute/subscript Unknown.fillna": "imputation",
    "attribute/subscript Unknown.replace": "imputation",
    "attribute/subscript Any.fillna": "imputation",
    "attribute/subscript Any.replace": "imputation",

    # sklearn-pandas
    "instance.method() sklearn_pandas.CategoricalImputer.fit": "imputation",
    "instance.method() sklearn_pandas.CategoricalImputer.transform": "imputation",
    "instance.method() sklearn_pandas.CategoricalImputer.fit_transform": "imputation",


    # =========================================================
    # Binning / discretization
    # =========================================================
    "module.function() pandas.cut": "binning",
    "module.function() pandas.qcut": "binning",


    # =========================================================
    # Text vectorization
    # =========================================================
    "instance.method() sklearn.feature_extraction.text.CountVectorizer.fit_transform": "text_vectorization",
    "inline.instance.method() sklearn.feature_extraction.text.CountVectorizer.fit_transform": "text_vectorization",

    "instance.method() sklearn.feature_extraction.text.TfidfVectorizer.fit": "text_vectorization",
    "instance.method() sklearn.feature_extraction.text.TfidfVectorizer.fit_transform": "text_vectorization",
    "instance.method() sklearn.feature_extraction.text.TfidfVectorizer.transform": "text_vectorization",

    "instance.method() sklearn.feature_extraction.text.TfidfTransformer.fit_transform": "text_vectorization",
    "instance.method() sklearn.feature_extraction.text.TfidfTransformer.transform": "text_vectorization",


    # =========================================================
    # Dimensionality reduction
    # =========================================================
    "instance.method() sklearn.decomposition.PCA.fit": "dimensionality_reduction",
    "instance.method() sklearn.decomposition.PCA.transform": "dimensionality_reduction",
    "instance.method() sklearn.decomposition.PCA.fit_transform": "dimensionality_reduction",

    "inline.instance.method() sklearn.decomposition.PCA.fit_transform": "dimensionality_reduction",

    "instance.method() sklearn.preprocessing.PolynomialFeatures.fit_transform": "dimensionality_reduction",


    # =========================================================
    # Feature selection
    # =========================================================
    "instance.method() sklearn.feature_selection.VarianceThreshold.fit_transform": "feature_selection",
    "instance.method() sklearn.feature_selection.VarianceThreshold.transform": "feature_selection",

    "instance.method() sklearn.feature_selection.SelectKBest.fit_transform": "feature_selection",
    "instance.method() sklearn.feature_selection.SelectKBest.transform": "feature_selection",

    "instance.method() sklearn.feature_selection.SelectFromModel.fit": "feature_selection",


    # =========================================================
    # Resampling / class imbalance (overlap leakage)
    # =========================================================
    "instance.method() imblearn.over_sampling.SMOTE.fit_resample": "resampling",
    "instance.method() imblearn.over_sampling.SMOTE.fit_sample": "resampling",

    "inline.instance.method() imblearn.over_sampling.SMOTE.fit_resample": "resampling",

    "instance.method() imblearn.over_sampling.SVMSMOTE.fit_resample": "resampling",
    "instance.method() imblearn.over_sampling.ADASYN.fit_sample": "resampling",

    "instance.method() imblearn.over_sampling.RandomOverSampler.fit_resample": "resampling",
    "instance.method() imblearn.under_sampling.RandomUnderSampler.fit_resample": "resampling",


    # =========================================================
    # Statistical leakage
    # =========================================================
    "Variable.method() pandas.DataFrame.corr": "statistical_leakage",
    "attribute/subscript pandas.DataFrame.corr": "statistical_leakage",
}







# =========================
# FILE + METADATA LOADING
# =========================

def load_notebook_code(py_path: str) -> str:
    with open(f"{NOTEBOOK_DIR}/{py_path}.py", "r", encoding="utf-8") as f:
        return f.read()


def load_type_env(py_file_path: str) -> Dict[str, str]:
    """
    Load type inference results from <file>.py.json
    Format:
      var -> ["var", "pandas.DataFrame"]
    """
    json_path = f"{NOTEBOOK_DIR}/{py_file_path}.py.json"
    if not os.path.exists(json_path):
        return {}

    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    type_env = {}
    for var, info in raw.items():
        if isinstance(info, list) and len(info) == 2:
            _, typ = info
            type_env[var] = typ

    return type_env


def load_slice_lines(py_path: str, pair: str) -> Set[int]:
    """
    Load original line numbers for a given pipeline slice.
    """
    mapping_path = f"{NOTEBOOK_DIR}/{py_path}-fact/_snippets/{pair}_mapping.fact"

    allowed_lines = set()

    if not os.path.exists(mapping_path):
        return allowed_lines

    with open(mapping_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                allowed_lines.add(int(parts[1]))

    return allowed_lines


# =========================
# AST VISITOR (SLICE-AWARE)
# =========================

class APIUsageVisitor(ast.NodeVisitor):
    def __init__(self, type_env: Dict[str, str], allowed_lines: Set[int]):
        self.imports: Dict[str, str] = {}
        self.instances: Dict[str, str] = {}
        self.type_env: Dict[str, str] = type_env
        self.allowed_lines = allowed_lines

        self.calls: List[str] = []
        self.used_libs: Set[str] = set()

    # -------- IMPORTS (GLOBAL) --------

    def visit_Import(self, node):
        for alias in node.names:
            name = alias.name
            asname = alias.asname or name.split(".")[0]
            self.imports[asname] = name
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.module is None:
            return
        for alias in node.names:
            asname = alias.asname or alias.name
            self.imports[asname] = f"{node.module}.{alias.name}"
        self.generic_visit(node)

    # -------- OBJECT INSTANTIATION --------

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call):
            func = node.value.func

            # ---------------------------------
            # Case A: Direct constructor
            #   PCA(...)
            # ---------------------------------
            if isinstance(func, ast.Name) and func.id in self.imports:
                class_path = self.imports[func.id]
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.instances[target.id] = class_path

            # ---------------------------------
            # Case B: Module.Class(...)
            #   decomposition.PCA(...)
            # ---------------------------------
            elif isinstance(func, ast.Attribute):
                base = func.value
                class_name = func.attr

                if isinstance(base, ast.Name) and base.id in self.imports:
                    module_path = self.imports[base.id]
                    class_path = f"{module_path}.{class_name}"

                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            self.instances[target.id] = class_path

        self.generic_visit(node)


    # -------- CALLS (SLICE-RESTRICTED) --------
    def _get_root_name(self, node):
        """
        Extract left-most variable name from nested expressions.
        Examples:
        X.Defenders.fillna -> X
        dataset['col'].replace -> dataset
        """
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        if isinstance(node, ast.Name):
            return node.id
        return None

    def visit_Call(self, node):
        if hasattr(node, "lineno") and node.lineno not in self.allowed_lines:
            self.generic_visit(node)
            return
        

        if isinstance(node.func, ast.Attribute):
            base = node.func.value
            method = node.func.attr
            
            # ---------------------------------
            # Case 1: sklearn instance.method()
            # ---------------------------------
            if isinstance(base, ast.Name) and base.id in self.instances:
                class_path = self.instances[base.id]
                full_api = f"instance.method() {class_path}.{method}"
                self.calls.append(full_api)
                self.used_libs.add(class_path.split(".")[0])
                #print(full_api)
                
            # ---------------------------------
            # Case 1.5: inline instantiation + method
            #   StandardScaler().fit_transform(...)
            # ---------------------------------
            elif (
                isinstance(base, ast.Call)
                and isinstance(base.func, ast.Name)
                and base.func.id in self.imports
            ):  
                #print(self.imports)
                class_path = self.imports[base.func.id]
                full_api = f"inline.instance.method() {class_path}.{method}"
                self.calls.append(full_api)
                self.used_libs.add(class_path.split(".")[0])
                #print(full_api)

            # ---------------------------------
            # Case 2: module.function()
            # ---------------------------------
            elif isinstance(base, ast.Name) and base.id in self.imports:
                module_path = self.imports[base.id]
                full_api = f"module.function() {module_path}.{method}"
                self.calls.append(full_api)
                self.used_libs.add(module_path.split(".")[0])
                #print(full_api)

            # ---------------------------------
            # Case 3: pandas variable.method() (type inference)
            # ---------------------------------
            elif (
                isinstance(base, ast.Name)
                and base.id in self.type_env
                #and self.type_env[base.id].startswith("pandas.")
            ):
                var_type = self.type_env[base.id]
                full_api = f"Variable.method() {var_type}.{method}"
                self.calls.append(full_api)
                #print(full_api)

            # ---------------------------------
            # Case 4: pandas column method
            #   X.col.fillna(...)
            #   df['col'].replace(...)
            # ---------------------------------
            elif isinstance(base, (ast.Attribute, ast.Subscript)):
                root = self._get_root_name(base)
                if (
                    root
                    and root in self.type_env
                    #and self.type_env[root].startswith("pandas.")
                ):
                    var_type = self.type_env[root]
                    full_api = f"attribute/subscript {var_type}.{method}"
                    self.calls.append(full_api)
                    #print(full_api)

        self.generic_visit(node)



# =========================
# ANALYSIS LOGIC (PER SLICE)
# =========================

def analyze_notebook(py_path: str, pair: str):
    code = load_notebook_code(py_path)
    tree = ast.parse(code)

    type_env = load_type_env(py_path)
    allowed_lines = load_slice_lines(py_path, pair)

    visitor = APIUsageVisitor(type_env, allowed_lines)
    visitor.visit(tree)

    leaky_calls = []
    leaky_categories = []

    for api in visitor.calls:
        if api in LEAKY_APIS:
            leaky_calls.append(api)
            leaky_categories.append(LEAKY_APIS[api])

    return {
        "used_libraries": visitor.used_libs,
        "all_api_calls": visitor.calls,
        "leaky_api_calls": leaky_calls,
        "leaky_categories": leaky_categories,
    }


# =========================
# CORPUS-LEVEL AGGREGATION
# =========================

def analyze_corpus(csv_rows: List[Dict[str, str]]):
    lib_counter = Counter()
    api_counter = Counter()
    leaky_api_counter = Counter()
    category_counter = Counter()

    per_slice_results = []

    for row in csv_rows:
        py_path = f"GitHubCrawler-{row["file"]}" if os.path.exists(NOTEBOOK_DIR+"/"+f"GitHubCrawler-{row["file"]}.py") else row["file"]

        pair = row["pair"]

        print(f"Analyzing {py_path} [{pair}]")
        result = analyze_notebook(py_path, pair)
        per_slice_results.append(result)

        for lib in result["used_libraries"]:
            lib_counter[lib] += 1

        api_counter.update(result["all_api_calls"])
        leaky_api_counter.update(result["leaky_api_calls"])
        category_counter.update(result["leaky_categories"])

    return {
        "library_usage": lib_counter,
        "api_usage": api_counter,
        "leaky_api_usage": leaky_api_counter,
        "leakage_categories": category_counter,
        "per_slice": per_slice_results,
    }


import csv
from typing import List, Dict


def load_pairs_csv(csv_path: str) -> List[Dict[str, str]]:
    """
    Load CSV containing:
      - file : path to .py file
      - pair : pipeline/model-pair identifier
    """
    rows = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "file" not in row or "pair" not in row:
                raise ValueError("CSV must contain 'file' and 'pair' columns")
            rows.append({
                "file": row["file"],
                "pair": row["pair"],
            })

    return rows

def augment_csv_with_leaky_apis(
    csv_rows: List[Dict[str, str]],
    output_csv_path: str
):
    augmented_rows = []

    for row in csv_rows:
        py_path = f"GitHubCrawler-{row["file"]}" if os.path.exists(NOTEBOOK_DIR+"/"+f"GitHubCrawler-{row["file"]}.py") else row["file"]
        pair = row["pair"]

        print(f"Augmenting {py_path} [{pair}]")

        result = analyze_notebook(py_path, pair)

        # JSON-encode the list for safe CSV storage
        row_augmented = dict(row)
        row_augmented["potentially_leaky_apis"] = json.dumps(
            result["leaky_api_calls"]
        )

        augmented_rows.append(row_augmented)

    # Write augmented CSV
    fieldnames = augmented_rows[0].keys()

    with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(augmented_rows)

    print(f"\nAugmented CSV written to: {output_csv_path}")


# =========================
# MAIN
# =========================

if __name__ == "__main__":
    PAIRS_CSV = "./Data/Dataset annotation.csv"#"Full dataset - deduplicated.csv" 

    print(f"Loading annotated pipeline pairs from {PAIRS_CSV} ...")
    csv_rows = load_pairs_csv(PAIRS_CSV)

    print(f"Analyzing {len(csv_rows)} annotated pipelines ...")
    results = analyze_corpus(csv_rows)
        
    from collapse_and_rank_apis import run_postprocessing

    collapsed_api_usage = run_postprocessing(results, top_k=20)
