/**
 * 贝叶斯回归视角预测器
 *
 * 原理：使用贝叶斯线性回归对用户全景视角轨迹进行在线建模和预测。
 * 模型: θ(t) = Φ(t) · w + ε, ε ~ N(0, σ²I)
 * 先验: w ~ N(μ₀, Σ₀)
 * 后验: w | D ~ N(μₙ, Σₙ)
 *   Σₙ = (Σ₀⁻¹ + (1/σ²) Φᵀ Φ)⁻¹
 *   μₙ = Σₙ (Σ₀⁻¹ μ₀ + (1/σ²) Φᵀ y)
 *
 * 应用场景：自动驾驶全景感知中的注意力预测、预渲染优化
 */

/**
 * 3D 方向向量
 */
export type GazeDirection = {
  /** 水平角（弧度） -π ~ π */
  yaw: number
  /** 垂直角（弧度） -π/2 ~ π/2 */
  pitch: number
  /** 时间戳（ms） */
  timestamp: number
}

/**
 * 贝叶斯预测结果
 */
export type GazePrediction = {
  /** 预测水平角 */
  yaw: number
  /** 预测垂直角 */
  pitch: number
  /** 预测不确定性（标准差） */
  uncertaintyYaw: number
  uncertaintyPitch: number
  /** 注意力概率分布 (6个方向: front, back, left, right, up, down) */
  attentionDistribution: AttentionDistribution
  /** 置信度 0~1 */
  confidence: number
}

/**
 * 注意力概率分布（6面体方向）
 */
export type AttentionDistribution = {
  front: number
  back: number
  left: number
  right: number
  up: number
  down: number
}

/**
 * 贝叶斯回归配置
 */
export type BayesianGazePredictorOptions = {
  /** 观测噪声方差 σ² */
  noiseVariance?: number
  /** 先验权重方差 */
  priorVariance?: number
  /** 基函数阶数（多项式阶数） */
  basisOrder?: number
  /** 历史窗口大小 */
  historyWindowSize?: number
  /** 预测时间步长（ms） */
  predictionHorizon?: number
  /** 最小观测数量，达到后开始预测 */
  minObservations?: number
}

// ============= 矩阵运算工具 =============

/**
 * 简易矩阵类，用于贝叶斯回归的线性代数运算
 * 无第三方依赖，纯 TypeScript 实现
 */
class Matrix {
  public data: number[][]
  public rows: number
  public cols: number

  constructor(rows: number, cols: number, fill = 0) {
    this.rows = rows
    this.cols = cols
    this.data = Array.from({length: rows}, () => Array.from({length: cols}, () => fill))
  }

  static fromArray(arr: number[][]): Matrix {
    const m = new Matrix(arr.length, arr[0].length)
    m.data = arr.map(row => [...row])
    return m
  }

  static identity(n: number): Matrix {
    const m = new Matrix(n, n)
    for (let i = 0; i < n; i++) m.data[i][i] = 1
    return m
  }

  static zeros(rows: number, cols: number): Matrix {
    return new Matrix(rows, cols, 0)
  }

  clone(): Matrix {
    return Matrix.fromArray(this.data)
  }

  transpose(): Matrix {
    const result = new Matrix(this.cols, this.rows)
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) {
        result.data[j][i] = this.data[i][j]
      }
    }
    return result
  }

  add(other: Matrix): Matrix {
    const result = new Matrix(this.rows, this.cols)
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) {
        result.data[i][j] = this.data[i][j] + other.data[i][j]
      }
    }
    return result
  }

  subtract(other: Matrix): Matrix {
    const result = new Matrix(this.rows, this.cols)
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) {
        result.data[i][j] = this.data[i][j] - other.data[i][j]
      }
    }
    return result
  }

  multiply(other: Matrix): Matrix {
    if (this.cols !== other.rows) {
      throw new Error(`Matrix dimensions mismatch: ${this.rows}x${this.cols} * ${other.rows}x${other.cols}`)
    }
    const result = new Matrix(this.rows, other.cols)
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < other.cols; j++) {
        let sum = 0
        for (let k = 0; k < this.cols; k++) {
          sum += this.data[i][k] * other.data[k][j]
        }
        result.data[i][j] = sum
      }
    }
    return result
  }

  scale(scalar: number): Matrix {
    const result = new Matrix(this.rows, this.cols)
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) {
        result.data[i][j] = this.data[i][j] * scalar
      }
    }
    return result
  }

  /**
   * 矩阵求逆（高斯-约旦消元法）
   */
  inverse(): Matrix {
    if (this.rows !== this.cols) throw new Error('Only square matrices can be inverted')
    const n = this.rows
    // 增广矩阵 [A | I]
    const augmented = new Matrix(n, 2 * n)
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        augmented.data[i][j] = this.data[i][j]
      }
      augmented.data[i][i + n] = 1
    }

    // 前向消元
    for (let col = 0; col < n; col++) {
      // 选主元
      let maxRow = col
      let maxVal = Math.abs(augmented.data[col][col])
      for (let row = col + 1; row < n; row++) {
        if (Math.abs(augmented.data[row][col]) > maxVal) {
          maxVal = Math.abs(augmented.data[row][col])
          maxRow = row
        }
      }
      // 交换行
      if (maxRow !== col) {
        ;[augmented.data[col], augmented.data[maxRow]] = [augmented.data[maxRow], augmented.data[col]]
      }

      const pivot = augmented.data[col][col]
      if (Math.abs(pivot) < 1e-12) {
        // 奇异矩阵，返回对角加正则化
        const reg = Matrix.identity(n).scale(1e-6)
        return this.add(reg).inverse()
      }

      // 归一化当前行
      for (let j = 0; j < 2 * n; j++) {
        augmented.data[col][j] /= pivot
      }

      // 消元
      for (let row = 0; row < n; row++) {
        if (row === col) continue
        const factor = augmented.data[row][col]
        for (let j = 0; j < 2 * n; j++) {
          augmented.data[row][j] -= factor * augmented.data[col][j]
        }
      }
    }

    // 提取逆矩阵
    const result = new Matrix(n, n)
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        result.data[i][j] = augmented.data[i][j + n]
      }
    }
    return result
  }

  /**
   * 获取对角线元素
   */
  diagonal(): number[] {
    const diag: number[] = []
    const minDim = Math.min(this.rows, this.cols)
    for (let i = 0; i < minDim; i++) {
      diag.push(this.data[i][i])
    }
    return diag
  }

  /**
   * 将列向量转为一维数组
   */
  toVector(): number[] {
    if (this.cols !== 1) throw new Error('Not a column vector')
    return this.data.map(row => row[0])
  }

  /**
   * 从一维数组创建列向量
   */
  static fromVector(arr: number[]): Matrix {
    const m = new Matrix(arr.length, 1)
    for (let i = 0; i < arr.length; i++) {
      m.data[i][0] = arr[i]
    }
    return m
  }
}

// ============= 贝叶斯视角预测器 =============

export class BayesianGazePredictor {
  private options: Required<BayesianGazePredictorOptions>

  /** 历史观测数据 */
  private gazeHistory: GazeDirection[] = []

  /** 贝叶斯后验参数 - Yaw 维度 */
  private posteriorMeanYaw: Matrix
  private posteriorCovYaw: Matrix

  /** 贝叶斯后验参数 - Pitch 维度 */
  private posteriorMeanPitch: Matrix
  private posteriorCovPitch: Matrix

  /** 基函数维度 */
  private basisDim: number

  /** 起始时间 */
  private startTime = 0

  /** 是否已初始化 */
  private initialized = false

  constructor(options: BayesianGazePredictorOptions = {}) {
    this.options = {
      noiseVariance: options.noiseVariance ?? 0.05,
      priorVariance: options.priorVariance ?? 1.0,
      basisOrder: options.basisOrder ?? 3,
      historyWindowSize: options.historyWindowSize ?? 100,
      predictionHorizon: options.predictionHorizon ?? 200,
      minObservations: options.minObservations ?? 5
    }

    // 基函数维度 = 多项式阶数 + 1 (含常数项)
    this.basisDim = this.options.basisOrder + 1

    // 初始化先验分布 w ~ N(0, priorVariance * I)
    this.posteriorMeanYaw = Matrix.zeros(this.basisDim, 1)
    this.posteriorCovYaw = Matrix.identity(this.basisDim).scale(this.options.priorVariance)
    this.posteriorMeanPitch = Matrix.zeros(this.basisDim, 1)
    this.posteriorCovPitch = Matrix.identity(this.basisDim).scale(this.options.priorVariance)
  }

  /**
   * 计算多项式基函数 Φ(t) = [1, t, t², t³, ...]
   * @param t 归一化时间
   * @returns 基函数向量 (basisDim x 1)
   */
  private basisFunction(t: number): Matrix {
    const phi: number[] = []
    for (let i = 0; i <= this.options.basisOrder; i++) {
      phi.push(Math.pow(t, i))
    }
    return Matrix.fromVector(phi)
  }

  /**
   * 归一化时间到 [0, 1] 范围
   */
  private normalizeTime(timestamp: number): number {
    if (!this.startTime) this.startTime = timestamp
    const elapsed = timestamp - this.startTime
    // 将时间窗口归一化到 [0, 1]
    const windowMs = this.options.historyWindowSize * 16 // 假设 ~60fps
    return Math.min(elapsed / Math.max(windowMs, 1), 10)
  }

  /**
   * 贝叶斯在线更新
   * 后验公式:
   *   Σₙ = (Σ₀⁻¹ + (1/σ²) ΦᵀΦ)⁻¹
   *   μₙ = Σₙ (Σ₀⁻¹ μ₀ + (1/σ²) Φᵀ y)
   */
  private bayesianUpdate(
    phi: Matrix,
    y: number,
    priorMean: Matrix,
    priorCov: Matrix
  ): {mean: Matrix; cov: Matrix} {
    const sigma2 = this.options.noiseVariance
    const phiT = phi.transpose()

    // Σₙ⁻¹ = Σ₀⁻¹ + (1/σ²) ΦᵀΦ
    const priorCovInv = priorCov.inverse()
    const phiTphi = phiT.multiply(phi) // 1xD * Dx1 -> 不对，phi是Dx1, phiT是1xD
    // phi: Dx1, phiT: 1xD => phi * phiT: DxD
    const phiPhiT = phi.multiply(phiT)
    const posteriorCovInv = priorCovInv.add(phiPhiT.scale(1 / sigma2))
    const posteriorCov = posteriorCovInv.inverse()

    // μₙ = Σₙ (Σ₀⁻¹ μ₀ + (1/σ²) Φ y)
    const term1 = priorCovInv.multiply(priorMean)
    const term2 = phi.scale(y / sigma2)
    const posteriorMean = posteriorCov.multiply(term1.add(term2))

    return {mean: posteriorMean, cov: posteriorCov}
  }

  /**
   * 添加新的视角观测并更新贝叶斯模型
   * @param gaze 视角观测
   */
  public observe(gaze: GazeDirection): void {
    if (!this.initialized) {
      this.startTime = gaze.timestamp
      this.initialized = true
    }

    this.gazeHistory.push(gaze)

    // 窗口截断
    if (this.gazeHistory.length > this.options.historyWindowSize) {
      this.gazeHistory = this.gazeHistory.slice(-this.options.historyWindowSize)
      // 重新拟合整个窗口
      this.refitFromHistory()
      return
    }

    // 在线增量更新
    const t = this.normalizeTime(gaze.timestamp)
    const phi = this.basisFunction(t)

    // 更新 Yaw 后验
    const yawResult = this.bayesianUpdate(phi, gaze.yaw, this.posteriorMeanYaw, this.posteriorCovYaw)
    this.posteriorMeanYaw = yawResult.mean
    this.posteriorCovYaw = yawResult.cov

    // 更新 Pitch 后验
    const pitchResult = this.bayesianUpdate(phi, gaze.pitch, this.posteriorMeanPitch, this.posteriorCovPitch)
    this.posteriorMeanPitch = pitchResult.mean
    this.posteriorCovPitch = pitchResult.cov
  }

  /**
   * 从历史数据重新拟合贝叶斯模型（批量更新）
   * 使用完整公式:
   *   Σₙ = (Σ₀⁻¹ + (1/σ²) ΦᵀΦ)⁻¹
   *   μₙ = Σₙ (Σ₀⁻¹ μ₀ + (1/σ²) Φᵀ y)
   */
  private refitFromHistory(): void {
    const n = this.gazeHistory.length
    if (n === 0) return

    const sigma2 = this.options.noiseVariance

    // 重置先验
    const priorMean = Matrix.zeros(this.basisDim, 1)
    const priorCov = Matrix.identity(this.basisDim).scale(this.options.priorVariance)
    const priorCovInv = priorCov.inverse()

    // 重设起始时间
    this.startTime = this.gazeHistory[0].timestamp

    // 构建设计矩阵 Φ (N x D) 和目标向量 y (N x 1)
    const PhiData: number[][] = []
    const yYawData: number[] = []
    const yPitchData: number[] = []

    for (const gaze of this.gazeHistory) {
      const t = this.normalizeTime(gaze.timestamp)
      const phiRow: number[] = []
      for (let i = 0; i <= this.options.basisOrder; i++) {
        phiRow.push(Math.pow(t, i))
      }
      PhiData.push(phiRow)
      yYawData.push(gaze.yaw)
      yPitchData.push(gaze.pitch)
    }

    const Phi = Matrix.fromArray(PhiData)
    const PhiT = Phi.transpose()
    const PhiTPhi = PhiT.multiply(Phi)

    const yYaw = Matrix.fromVector(yYawData)
    const yPitch = Matrix.fromVector(yPitchData)

    // Σₙ⁻¹ = Σ₀⁻¹ + (1/σ²) ΦᵀΦ
    const posteriorCovInv = priorCovInv.add(PhiTPhi.scale(1 / sigma2))
    const posteriorCov = posteriorCovInv.inverse()

    // μₙ = Σₙ (Σ₀⁻¹ μ₀ + (1/σ²) Φᵀ y)
    const term1 = priorCovInv.multiply(priorMean)

    const PhiTyYaw = PhiT.multiply(yYaw)
    this.posteriorCovYaw = posteriorCov.clone()
    this.posteriorMeanYaw = posteriorCov.multiply(term1.add(PhiTyYaw.scale(1 / sigma2)))

    const PhiTyPitch = PhiT.multiply(yPitch)
    this.posteriorCovPitch = posteriorCov.clone()
    this.posteriorMeanPitch = posteriorCov.multiply(term1.add(PhiTyPitch.scale(1 / sigma2)))
  }

  /**
   * 预测未来视角
   * @param horizonMs 预测时间范围（ms），默认使用配置
   * @returns 预测结果
   */
  public predict(horizonMs?: number): GazePrediction {
    const horizon = horizonMs ?? this.options.predictionHorizon

    if (this.gazeHistory.length < this.options.minObservations) {
      // 数据不足，返回均匀分布
      return {
        yaw: 0,
        pitch: 0,
        uncertaintyYaw: Math.PI,
        uncertaintyPitch: Math.PI / 2,
        attentionDistribution: {front: 1 / 6, back: 1 / 6, left: 1 / 6, right: 1 / 6, up: 1 / 6, down: 1 / 6},
        confidence: 0
      }
    }

    // 预测时刻
    const lastTimestamp = this.gazeHistory[this.gazeHistory.length - 1].timestamp
    const futureT = this.normalizeTime(lastTimestamp + horizon)
    const phi = this.basisFunction(futureT)
    const phiT = phi.transpose()

    // 预测均值: E[y*] = Φ(t*)ᵀ μₙ
    const predictedYaw = phiT.multiply(this.posteriorMeanYaw).data[0][0]
    const predictedPitch = phiT.multiply(this.posteriorMeanPitch).data[0][0]

    // 预测方差: Var[y*] = σ² + Φ(t*)ᵀ Σₙ Φ(t*)
    const predVarYaw = this.options.noiseVariance + phiT.multiply(this.posteriorCovYaw).multiply(phi).data[0][0]
    const predVarPitch = this.options.noiseVariance + phiT.multiply(this.posteriorCovPitch).multiply(phi).data[0][0]

    const uncertaintyYaw = Math.sqrt(Math.max(predVarYaw, 0))
    const uncertaintyPitch = Math.sqrt(Math.max(predVarPitch, 0))

    // 计算置信度: 1 / (1 + uncertainty)
    const confidence = 1 / (1 + (uncertaintyYaw + uncertaintyPitch) / 2)

    // 计算注意力概率分布
    const attentionDistribution = this.computeAttentionDistribution(
      predictedYaw,
      predictedPitch,
      uncertaintyYaw,
      uncertaintyPitch
    )

    return {
      yaw: this.clampAngle(predictedYaw),
      pitch: Math.max(-Math.PI / 2, Math.min(Math.PI / 2, predictedPitch)),
      uncertaintyYaw,
      uncertaintyPitch,
      attentionDistribution,
      confidence
    }
  }

  /**
   * 基于预测角度和不确定性计算六面体注意力概率分布
   * 使用高斯分布在球面上的投影
   */
  private computeAttentionDistribution(
    yaw: number,
    pitch: number,
    sigmaYaw: number,
    sigmaPitch: number
  ): AttentionDistribution {
    // 六个方向的中心角度 (yaw, pitch)
    const directions = {
      front: {yaw: 0, pitch: 0},
      back: {yaw: Math.PI, pitch: 0},
      left: {yaw: -Math.PI / 2, pitch: 0},
      right: {yaw: Math.PI / 2, pitch: 0},
      up: {yaw: 0, pitch: Math.PI / 2},
      down: {yaw: 0, pitch: -Math.PI / 2}
    }

    // 计算预测方向到各面中心的高斯概率密度
    const weights: Record<string, number> = {}
    let totalWeight = 0

    for (const [name, dir] of Object.entries(directions)) {
      // 角度差
      let dYaw = yaw - dir.yaw
      // 处理角度环绕
      while (dYaw > Math.PI) dYaw -= 2 * Math.PI
      while (dYaw < -Math.PI) dYaw += 2 * Math.PI
      const dPitch = pitch - dir.pitch

      // 二维高斯概率密度
      const exponent = -(dYaw * dYaw) / (2 * (sigmaYaw * sigmaYaw + 0.5)) - (dPitch * dPitch) / (2 * (sigmaPitch * sigmaPitch + 0.5))
      const w = Math.exp(exponent)

      weights[name] = w
      totalWeight += w
    }

    // 归一化
    if (totalWeight === 0) totalWeight = 1
    return {
      front: weights.front / totalWeight,
      back: weights.back / totalWeight,
      left: weights.left / totalWeight,
      right: weights.right / totalWeight,
      up: weights.up / totalWeight,
      down: weights.down / totalWeight
    }
  }

  /**
   * 将角度约束到 [-π, π]
   */
  private clampAngle(angle: number): number {
    while (angle > Math.PI) angle -= 2 * Math.PI
    while (angle < -Math.PI) angle += 2 * Math.PI
    return angle
  }

  /**
   * 获取当前历史数据长度
   */
  public getHistoryLength(): number {
    return this.gazeHistory.length
  }

  /**
   * 获取完整的历史观测数据
   */
  public getHistory(): GazeDirection[] {
    return [...this.gazeHistory]
  }

  /**
   * 重置预测器
   */
  public reset(): void {
    this.gazeHistory = []
    this.startTime = 0
    this.initialized = false
    this.posteriorMeanYaw = Matrix.zeros(this.basisDim, 1)
    this.posteriorCovYaw = Matrix.identity(this.basisDim).scale(this.options.priorVariance)
    this.posteriorMeanPitch = Matrix.zeros(this.basisDim, 1)
    this.posteriorCovPitch = Matrix.identity(this.basisDim).scale(this.options.priorVariance)
  }

  /**
   * 获取模型参数（用于调试/可视化）
   */
  public getModelParams(): {
    posteriorMeanYaw: number[]
    posteriorMeanPitch: number[]
    posteriorCovYawDiag: number[]
    posteriorCovPitchDiag: number[]
  } {
    return {
      posteriorMeanYaw: this.posteriorMeanYaw.toVector(),
      posteriorMeanPitch: this.posteriorMeanPitch.toVector(),
      posteriorCovYawDiag: this.posteriorCovYaw.diagonal(),
      posteriorCovPitchDiag: this.posteriorCovPitch.diagonal()
    }
  }
}
