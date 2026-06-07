import sys
import pandas as pd
import numpy as np
from pathlib import Path
import atexit

# 1. Cari path dari folder_utama (tempat main.py berada)
skrip_dir = Path(__file__).resolve().parent

# 2. Ambil path folder induknya (proyek_lsa)
folder_luar = skrip_dir.parent

# 3. Daftarkan folder luar tersebut ke dalam sistem pencarian Python
sys.path.append(str(folder_luar))

# 4. Sekarang Anda bisa melakukan import dengan normal
from engine_lsa import combination

# =====================================================================
# PENGATURAN LOG FILE (AUTOMATED CLEANUP)
# =====================================================================
log_file_path = skrip_dir / "log_proses_perataan.txt"
log_file = open(log_file_path, "w", encoding="utf-8")

# Simpan stdout asli untuk proses restorasi nanti
original_stdout = sys.stdout

class Logger(object):
    def __init__(self, terminal, logfile):
        self.terminal = terminal
        self.log = logfile

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        if not self.log.closed:
            self.log.flush()

# Mengalihkan stdout sistem ke Logger
sys.stdout = Logger(original_stdout, log_file)

# Fungsi untuk mengembalikan stdout dan menutup file secara aman saat exit
def cleanup_logging():
    sys.stdout = original_stdout
    log_file.close()

atexit.register(cleanup_logging)
# =====================================================================
        
# Membaca data sesuai format CSV Anda
df = pd.read_csv('data.csv')

# Representasi Vektor Pengamatan Asli (L)
# Urutan per titik: [x_lama, y_lama, x_baru, y_baru]
m = len(df)
L = np.zeros((4 * m, 1))
for i in range(m):
    L[4*i : 4*i+4] = [[df['Xlama'].iloc[i]], 
                      [df['Ylama'].iloc[i]], 
                      [df['xbaru'].iloc[i]], 
                      [df['ybaru'].iloc[i]]]

# Inisialisasi Nilai Awal Parameter (X_param) -> [a1, a2, x0, a3, a4, y0]
X_param = np.array([[5.0], [-5.0], [28.0], [-1.0], [1.0], [0.0]])

# Inisialisasi awal Vektor Residu (V) dengan nol
V = np.zeros((4 * m, 1))

# Matriks Bobot P (Ukuran 4m x 4m), asumsi ketelitian homogen (Identity Matrix)
P = np.eye(4 * m)

# Kriteria Henti Iterasi
epsilon = 1e-4
max_iter = 100
konvergen = False

print("Memulai Iterasi Gauss-Helmert...")
print(f"{'Iterasi':<10}{'Norm Delta X':<20}")
print("-" * 30)

# =====================================================================
# 2. LOOP ITERASI PERATAAN
# =====================================================================
for k in range(max_iter):
    a1, a2, x0, a3, a4, y0 = X_param.flatten()
    
    # Hitung koordinat taksiran saat ini (L_hat = L + V)
    L_hat = L + V
    
    A = np.zeros((2 * m, 6))
    B = np.zeros((2 * m, 4 * m))
    F_XLhat = np.zeros((2 * m, 1)) # Evaluasi fungsi dasar F(X, L_hat)
    
    for i in range(m):
        # Ambil koordinat hasil estimasi iterasi sebelumnya
        x_l, y_l, x_b, y_b = L_hat[4*i : 4*i+4].flatten()
        
        # Matriks Desain A_i (Turunan parsial terhadap parameter)
        A[2*i]     = [x_l, y_l, 1, 0, 0, 0]
        A[2*i + 1] = [0, 0, 0, x_l, y_l, 1]
        
        # Matriks Desain B_i (Turunan parsial terhadap pengamatan)
        B[2*i : 2*i+2, 4*i : 4*i+4] = [[a1, a2, -1,  0],
                                       [a3, a4,  0, -1]]
        
        # Nilai Fungsi F(X, L_hat)
        F_XLhat[2*i]     = a1*x_l + a2*y_l + x0 - x_b
        F_XLhat[2*i + 1] = a3*x_l + a4*y_l + y0 - y_b

    # Mekanisme matematika misclosure non-linier GHM: f = F(X, L_hat) - B * V_lama
    f_misclosure = F_XLhat - (B @ V)
    
    # Hitung koreksi dengan fungsi Kombinasi
    delta_X, V_baru, N = combination(2*m, 6, A, B, P, f_misclosure)
    
    # Update Parameter
    X_param += delta_X
    V = V_baru # Simpan residu absolut baru
    
    norm_dx = np.linalg.norm(delta_X)
    print(f"{k+1:<10}{norm_dx:<20.1e}")
    
    if norm_dx < epsilon:
        konvergen = True
        break

# =====================================================================
# 3. PERHITUNGAN STATISTIK A-POSTERIORI
# =====================================================================
if konvergen:
    Vt = np.transpose(V)
    dof = (2 * m) - 6
    var_apos = (Vt @ P @ V) / dof
    sigma_param = var_apos * np.linalg.inv(N)
    
    print("\n" + "="*40)
    print("HASIL PERATAAN KUADRAT TERKECIL KOMBINASI")
    print("="*40)
    print(f"Variansi A-Posteriori (Sigma0^2): {var_apos[0,0]:.4f}")
    print("\nParameter Transformasi Affine Terestimasi:")
    print(f"a1 (Skala/Rotasi X) : {X_param[0,0]:.6f} ± {np.sqrt(sigma_param[0,0]):.6f}")
    print(f"a2 (Skala/Rotasi X) : {X_param[1,0]:.6f} ± {np.sqrt(sigma_param[1,1]):.6f}")
    print(f"x0 (Translasi X)    : {X_param[2,0]:.6f} ± {np.sqrt(sigma_param[2,2]):.6f}")
    print(f"a3 (Skala/Rotasi Y) : {X_param[3,0]:.6f} ± {np.sqrt(sigma_param[3,3]):.6f}")
    print(f"a4 (Skala/Rotasi Y) : {X_param[4,0]:.6f} ± {np.sqrt(sigma_param[4,4]):.6f}")
    print(f"y0 (Translasi Y)    : {X_param[5,0]:.6f} ± {np.sqrt(sigma_param[5,5]):.6f}")
else:
    print("\nHits tidak konvergen dalam batas iterasi maksimum.")
