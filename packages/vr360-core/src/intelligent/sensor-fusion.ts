/**
 * 传感器融合引擎 - 卡尔曼滤波
 *
 * 模拟自动驾驶中的多传感器数据融合：
 *   - 鼠标/触摸 → 主动操控输入
 *   - 陀螺仪 (DeviceOrientation) → 设备姿态
 *   - 加速度计 (DeviceMotion) → 运动加速度
 *
 * 使用扩展卡尔曼滤波(EKF)融合多源传感器数据，
 * 输出平滑、低延迟的姿态估计。
 *
 * 状态向量: x = [yaw, pitch, yawRate, pitchRate]ᵀ
 * 观测向量: z = [yaw_obs, pitch_obs]ᵀ
 *
 * 状态转移: x(k+1) = F·x(k) + w, w ~ N(0, Q)
 * 观测模型: z(k) = H·x(k) + v, v ~ N(0, R)
 *
 * 卡尔曼更新:
 *   预测: x̂⁻ = F·x̂, P⁻ = F·P·Fᵀ + Q
 *   更新: K = P⁻·Hᵀ·(H·P⁻·Hᵀ + R)⁻¹
 *         x̂ = x̂⁻ + K·(z - H·x̂⁻)
 *         P = (I - K·H)·P⁻
 */

/**
 * 传感器类型
 */
export enum SensorType {
  /** 鼠标/触摸输入 */
  MOUSE = 'mouse',
  /** 陀螺仪 */
  GYROSCOPE = 'gyroscope',
  /** 加速度计 */
  ACCELEROMETER = 'accelerometer',
  /** 触摸拖拽 */
  TOUCH = 'touch'
}

/**
 * 传感器数据
 */
export type SensorReading = {
  type: SensorType
  /** 水平角（弧度） */
  yaw: number
  /** 垂直角（弧度） */
  pitch: number
  /** 角速度（弧度/秒），可选 */
  yawRate?: number
  pitchRate?: number
  /** 时间戳（ms） */
  timestamp: number
  /** 传感器可靠度 0~1 */
  reliability: number
}

/**
 * 融合后的姿态估计
 */
export type FusedState = {
  /** 估计水平角 */
  yaw: number
  /** 估计垂直角 */
  pitch: number
  /** 估计水平角速度 */
  yawRate: number
  /** 估计垂直角速度 */
  pitchRate: number
  /** 不确定性（协方差对角线） */
  uncertainty: {
    yaw: number
    pitch: number
    yawRate: number
    pitchRate: number
  }
  /** 各传感器贡献权重 */
  sensorWeights: Record<SensorType, number>
  /** 融合时间戳 */
  timestamp: number
}

/**
 * 传感器融合配置
 */
export type SensorFusionOptions = {
  /** 过程噪声方差（状态转移噪声） */
  processNoise?: number
  /** 观测噪声方差（传感器噪声） */
  measurementNoise?: number
  /** 各传感器的噪声系数 */
  sensorNoiseFactors?: Partial<Record<SensorType, number>>
  /** 初始状态不确定性 */
  initialUncertainty?: number
  /** 是否自动监听设备传感器 */
  autoListen?: boolean
}

/**
 * 4x4 矩阵运算（针对卡尔曼滤波优化的小型矩阵）
 */
class Mat4 {
  public d: number[] // 16 elements, row-major

  constructor(data?: number[]) {
    this.d = data ? [...data] : [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
  }

  static identity(): Mat4 {
    return new Mat4()
  }

  static zeros(): Mat4 {
    return new Mat4([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
  }

  static diag(a: number, b: number, c: number, dd: number): Mat4 {
    return new Mat4([a, 0, 0, 0, 0, b, 0, 0, 0, 0, c, 0, 0, 0, 0, dd])
  }

  get(r: number, c: number): number {
    return this.d[r * 4 + c]
  }

  set(r: number, c: number, v: number): void {
    this.d[r * 4 + c] = v
  }

  add(other: Mat4): Mat4 {
    const result = new Mat4()
    for (let i = 0; i < 16; i++) result.d[i] = this.d[i] + other.d[i]
    return result
  }

  subtract(other: Mat4): Mat4 {
    const result = new Mat4()
    for (let i = 0; i < 16; i++) result.d[i] = this.d[i] - other.d[i]
    return result
  }

  multiply(other: Mat4): Mat4 {
    const result = Mat4.zeros()
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        let sum = 0
        for (let k = 0; k < 4; k++) {
          sum += this.get(i, k) * other.get(k, j)
        }
        result.set(i, j, sum)
      }
    }
    return result
  }

  transpose(): Mat4 {
    const result = new Mat4()
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        result.set(i, j, this.get(j, i))
      }
    }
    return result
  }

  scale(s: number): Mat4 {
    const result = new Mat4()
    for (let i = 0; i < 16; i++) result.d[i] = this.d[i] * s
    return result
  }

  diagonal(): number[] {
    return [this.d[0], this.d[5], this.d[10], this.d[15]]
  }

  clone(): Mat4 {
    return new Mat4([...this.d])
  }
}

/**
 * 4x1 向量
 */
class Vec4 {
  public d: number[]

  constructor(a = 0, b = 0, c = 0, dd = 0) {
    this.d = [a, b, c, dd]
  }

  add(other: Vec4): Vec4 {
    return new Vec4(this.d[0] + other.d[0], this.d[1] + other.d[1], this.d[2] + other.d[2], this.d[3] + other.d[3])
  }

  subtract(other: Vec4): Vec4 {
    return new Vec4(this.d[0] - other.d[0], this.d[1] - other.d[1], this.d[2] - other.d[2], this.d[3] - other.d[3])
  }

  clone(): Vec4 {
    return new Vec4(...this.d)
  }
}

/**
 * 矩阵 × 向量
 */
function matVecMul(m: Mat4, v: Vec4): Vec4 {
  const result = new Vec4()
  for (let i = 0; i < 4; i++) {
    let sum = 0
    for (let j = 0; j < 4; j++) {
      sum += m.get(i, j) * v.d[j]
    }
    result.d[i] = sum
  }
  return result
}

/**
 * 2x2 矩阵求逆（用于卡尔曼增益中的 S 矩阵求逆）
 */
function inv2x2(a: number, b: number, c: number, d: number): [number, number, number, number] {
  const det = a * d - b * c
  if (Math.abs(det) < 1e-12) {
    // 添加正则化
    return inv2x2(a + 1e-6, b, c, d + 1e-6)
  }
  const invDet = 1 / det
  return [d * invDet, -b * invDet, -c * invDet, a * invDet]
}

/**
 * 传感器融合引擎 - 卡尔曼滤波实现
 */
export class SensorFusionEngine {
  private options: Required<Omit<SensorFusionOptions, 'sensorNoiseFactors' | 'autoListen'>> & {
    sensorNoiseFactors: Record<SensorType, number>
    autoListen: boolean
  }

  /** 状态向量 x = [yaw, pitch, yawRate, pitchRate]ᵀ */
  private state: Vec4

  /** 状态协方差矩阵 P */
  private covariance: Mat4

  /** 上次更新时间戳 */
  private lastTimestamp = 0

  /** 传感器贡献统计 */
  private sensorContributions: Record<SensorType, number> = {
    [SensorType.MOUSE]: 0,
    [SensorType.GYROSCOPE]: 0,
    [SensorType.ACCELEROMETER]: 0,
    [SensorType.TOUCH]: 0
  }

  /** 设备传感器监听器清理函数 */
  private cleanupFns: (() => void)[] = []

  /** 最近的传感器读数缓冲 */
  private sensorBuffer: SensorReading[] = []
  private maxBufferSize = 10

  constructor(options: SensorFusionOptions = {}) {
    this.options = {
      processNoise: options.processNoise ?? 0.01,
      measurementNoise: options.measurementNoise ?? 0.1,
      initialUncertainty: options.initialUncertainty ?? 1.0,
      autoListen: options.autoListen ?? false,
      sensorNoiseFactors: {
        [SensorType.MOUSE]: options.sensorNoiseFactors?.mouse ?? 0.05,
        [SensorType.GYROSCOPE]: options.sensorNoiseFactors?.gyroscope ?? 0.02,
        [SensorType.ACCELEROMETER]: options.sensorNoiseFactors?.accelerometer ?? 0.15,
        [SensorType.TOUCH]: options.sensorNoiseFactors?.touch ?? 0.08
      }
    }

    // 初始状态: 原点，零速度
    this.state = new Vec4(0, 0, 0, 0)

    // 初始协方差: 大不确定性
    const u = this.options.initialUncertainty
    this.covariance = Mat4.diag(u, u, u * 10, u * 10)

    if (this.options.autoListen) {
      this.startDeviceSensors()
    }
  }

  /**
   * 卡尔曼预测步骤
   * x̂⁻ = F·x̂
   * P⁻ = F·P·Fᵀ + Q
   *
   * @param dt 时间步长（秒）
   */
  private predict(dt: number): void {
    // 状态转移矩阵 F (匀速模型)
    // [yaw]      [1  0  dt  0 ] [yaw]
    // [pitch]  = [0  1  0   dt] [pitch]
    // [yawR]    [0  0  1   0 ] [yawRate]
    // [pitchR]  [0  0  0   1 ] [pitchRate]
    const F = Mat4.identity()
    F.set(0, 2, dt) // yaw += yawRate * dt
    F.set(1, 3, dt) // pitch += pitchRate * dt

    // 预测状态
    this.state = matVecMul(F, this.state)

    // 过程噪声矩阵 Q
    const q = this.options.processNoise
    const Q = Mat4.diag(q * dt, q * dt, q * dt * 10, q * dt * 10)

    // 预测协方差: P⁻ = F·P·Fᵀ + Q
    this.covariance = F.multiply(this.covariance).multiply(F.transpose()).add(Q)
  }

  /**
   * 卡尔曼更新步骤
   * K = P⁻·Hᵀ·(H·P⁻·Hᵀ + R)⁻¹
   * x̂ = x̂⁻ + K·(z - H·x̂⁻)
   * P = (I - K·H)·P⁻
   *
   * @param measurement 观测值 [yaw, pitch]
   * @param R_diag 观测噪声方差 [σ²_yaw, σ²_pitch]
   */
  private update(measurement: [number, number], R_diag: [number, number]): void {
    // 观测矩阵 H (只观测 yaw 和 pitch)
    // z = [yaw_obs, pitch_obs] = H·x = [[1,0,0,0],[0,1,0,0]] · x
    // 这里直接用矩阵运算

    const P = this.covariance

    // 创新: y = z - H·x̂⁻
    const innovYaw = measurement[0] - this.state.d[0]
    const innovPitch = measurement[1] - this.state.d[1]

    // S = H·P·Hᵀ + R (2x2 矩阵)
    const S00 = P.get(0, 0) + R_diag[0]
    const S01 = P.get(0, 1)
    const S10 = P.get(1, 0)
    const S11 = P.get(1, 1) + R_diag[1]

    // S⁻¹ (2x2 求逆)
    const [Si00, Si01, Si10, Si11] = inv2x2(S00, S01, S10, S11)

    // 卡尔曼增益 K = P·Hᵀ·S⁻¹ (4x2 矩阵)
    // P·Hᵀ 的第 i 行第 j 列 = P(i,j), j=0,1
    // K(i,j) = sum_k P(i,k) * Si(k,j) for k=0,1
    const K = new Array(8) // 4x2 矩阵，行优先
    for (let i = 0; i < 4; i++) {
      const ph0 = P.get(i, 0) // P·Hᵀ 的第 i 行第 0 列
      const ph1 = P.get(i, 1) // P·Hᵀ 的第 i 行第 1 列
      K[i * 2 + 0] = ph0 * Si00 + ph1 * Si10
      K[i * 2 + 1] = ph0 * Si01 + ph1 * Si11
    }

    // 更新状态: x̂ = x̂⁻ + K·y
    for (let i = 0; i < 4; i++) {
      this.state.d[i] += K[i * 2] * innovYaw + K[i * 2 + 1] * innovPitch
    }

    // 更新协方差: P = (I - K·H)·P⁻
    // K·H 是 4x4 矩阵，(K·H)(i,j) = K(i,0)*H(0,j) + K(i,1)*H(1,j)
    // H(0,j) = δ(j,0), H(1,j) = δ(j,1)
    // 所以 (K·H)(i,j) = K(i,j) if j<2, else 0
    const KH = Mat4.zeros()
    for (let i = 0; i < 4; i++) {
      KH.set(i, 0, K[i * 2])
      KH.set(i, 1, K[i * 2 + 1])
    }
    this.covariance = Mat4.identity().subtract(KH).multiply(P)
  }

  /**
   * 处理传感器读数
   * @param reading 传感器读数
   * @returns 融合后的状态估计
   */
  public processSensorReading(reading: SensorReading): FusedState {
    const dt = this.lastTimestamp > 0 ? (reading.timestamp - this.lastTimestamp) / 1000 : 1 / 60
    this.lastTimestamp = reading.timestamp

    // 缓冲传感器数据
    this.sensorBuffer.push(reading)
    if (this.sensorBuffer.length > this.maxBufferSize) {
      this.sensorBuffer.shift()
    }

    // 预测步骤
    if (dt > 0 && dt < 1) {
      this.predict(dt)
    }

    // 根据传感器类型和可靠度计算观测噪声
    const noiseFactor = this.options.sensorNoiseFactors[reading.type]
    const reliabilityFactor = Math.max(0.1, reading.reliability)
    const R_yaw = (this.options.measurementNoise * noiseFactor) / reliabilityFactor
    const R_pitch = (this.options.measurementNoise * noiseFactor) / reliabilityFactor

    // 更新步骤
    this.update([reading.yaw, reading.pitch], [R_yaw, R_pitch])

    // 如果有角速度数据，也融合进来（作为额外观测）
    if (reading.yawRate !== undefined && reading.pitchRate !== undefined) {
      this.updateRates(reading.yawRate, reading.pitchRate, noiseFactor * 2)
    }

    // 角度约束
    this.state.d[0] = this.clampAngle(this.state.d[0])
    this.state.d[1] = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, this.state.d[1]))

    // 更新传感器贡献统计
    this.sensorContributions[reading.type] += reliabilityFactor
    const totalContrib = Object.values(this.sensorContributions).reduce((s, v) => s + v, 0) || 1

    const diag = this.covariance.diagonal()

    return {
      yaw: this.state.d[0],
      pitch: this.state.d[1],
      yawRate: this.state.d[2],
      pitchRate: this.state.d[3],
      uncertainty: {
        yaw: Math.sqrt(Math.max(diag[0], 0)),
        pitch: Math.sqrt(Math.max(diag[1], 0)),
        yawRate: Math.sqrt(Math.max(diag[2], 0)),
        pitchRate: Math.sqrt(Math.max(diag[3], 0))
      },
      sensorWeights: {
        [SensorType.MOUSE]: this.sensorContributions[SensorType.MOUSE] / totalContrib,
        [SensorType.GYROSCOPE]: this.sensorContributions[SensorType.GYROSCOPE] / totalContrib,
        [SensorType.ACCELEROMETER]: this.sensorContributions[SensorType.ACCELEROMETER] / totalContrib,
        [SensorType.TOUCH]: this.sensorContributions[SensorType.TOUCH] / totalContrib
      },
      timestamp: reading.timestamp
    }
  }

  /**
   * 融合角速度观测（额外的观测维度）
   */
  private updateRates(yawRate: number, pitchRate: number, noise: number): void {
    // 直接更新状态中的角速度分量
    // 使用简单的加权平均而非完整卡尔曼（避免维度不匹配）
    const alpha = 1 / (1 + noise)
    this.state.d[2] = alpha * yawRate + (1 - alpha) * this.state.d[2]
    this.state.d[3] = alpha * pitchRate + (1 - alpha) * this.state.d[3]
  }

  /**
   * 约束角度到 [-π, π]
   */
  private clampAngle(angle: number): number {
    while (angle > Math.PI) angle -= 2 * Math.PI
    while (angle < -Math.PI) angle += 2 * Math.PI
    return angle
  }

  /**
   * 从 OrbitControls 鼠标事件生成传感器读数
   * @param spherical Three.js 球坐标 {theta, phi}
   * @returns 传感器读数
   */
  public static fromOrbitControls(spherical: {theta: number; phi: number}): SensorReading {
    return {
      type: SensorType.MOUSE,
      yaw: spherical.theta,
      pitch: Math.PI / 2 - spherical.phi,
      timestamp: performance.now(),
      reliability: 0.95
    }
  }

  /**
   * 从 DeviceOrientationEvent 生成传感器读数
   */
  public static fromDeviceOrientation(event: {
    alpha: number | null
    beta: number | null
    gamma: number | null
  }): SensorReading {
    const alpha = ((event.alpha ?? 0) * Math.PI) / 180
    const beta = ((event.beta ?? 0) * Math.PI) / 180
    return {
      type: SensorType.GYROSCOPE,
      yaw: alpha,
      pitch: beta,
      timestamp: performance.now(),
      reliability: 0.8
    }
  }

  /**
   * 从 DeviceMotionEvent 生成传感器读数
   */
  public static fromDeviceMotion(event: {
    rotationRate?: {alpha: number | null; beta: number | null; gamma: number | null} | null
  }): SensorReading | null {
    if (!event.rotationRate) return null
    const alphaRate = ((event.rotationRate.alpha ?? 0) * Math.PI) / 180
    const betaRate = ((event.rotationRate.beta ?? 0) * Math.PI) / 180
    return {
      type: SensorType.ACCELEROMETER,
      yaw: 0,
      pitch: 0,
      yawRate: alphaRate,
      pitchRate: betaRate,
      timestamp: performance.now(),
      reliability: 0.6
    }
  }

  /**
   * 自动监听设备传感器
   */
  public startDeviceSensors(): void {
    // 陀螺仪
    const orientationHandler = (event: DeviceOrientationEvent) => {
      const reading = SensorFusionEngine.fromDeviceOrientation(event)
      this.processSensorReading(reading)
    }
    window.addEventListener('deviceorientation', orientationHandler)
    this.cleanupFns.push(() => window.removeEventListener('deviceorientation', orientationHandler))

    // 加速度计
    const motionHandler = (event: DeviceMotionEvent) => {
      const reading = SensorFusionEngine.fromDeviceMotion(event)
      if (reading) this.processSensorReading(reading)
    }
    window.addEventListener('devicemotion', motionHandler)
    this.cleanupFns.push(() => window.removeEventListener('devicemotion', motionHandler))
  }

  /**
   * 获取当前状态
   */
  public getCurrentState(): FusedState {
    const diag = this.covariance.diagonal()
    const totalContrib = Object.values(this.sensorContributions).reduce((s, v) => s + v, 0) || 1

    return {
      yaw: this.state.d[0],
      pitch: this.state.d[1],
      yawRate: this.state.d[2],
      pitchRate: this.state.d[3],
      uncertainty: {
        yaw: Math.sqrt(Math.max(diag[0], 0)),
        pitch: Math.sqrt(Math.max(diag[1], 0)),
        yawRate: Math.sqrt(Math.max(diag[2], 0)),
        pitchRate: Math.sqrt(Math.max(diag[3], 0))
      },
      sensorWeights: {
        [SensorType.MOUSE]: this.sensorContributions[SensorType.MOUSE] / totalContrib,
        [SensorType.GYROSCOPE]: this.sensorContributions[SensorType.GYROSCOPE] / totalContrib,
        [SensorType.ACCELEROMETER]: this.sensorContributions[SensorType.ACCELEROMETER] / totalContrib,
        [SensorType.TOUCH]: this.sensorContributions[SensorType.TOUCH] / totalContrib
      },
      timestamp: this.lastTimestamp
    }
  }

  /**
   * 重置
   */
  public reset(): void {
    const u = this.options.initialUncertainty
    this.state = new Vec4(0, 0, 0, 0)
    this.covariance = Mat4.diag(u, u, u * 10, u * 10)
    this.lastTimestamp = 0
    this.sensorBuffer = []
    this.sensorContributions = {
      [SensorType.MOUSE]: 0,
      [SensorType.GYROSCOPE]: 0,
      [SensorType.ACCELEROMETER]: 0,
      [SensorType.TOUCH]: 0
    }
  }

  /**
   * 销毁
   */
  public destroy(): void {
    this.cleanupFns.forEach(fn => fn())
    this.cleanupFns = []
    this.reset()
  }
}
