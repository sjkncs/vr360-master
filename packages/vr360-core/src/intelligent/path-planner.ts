/**
 * A* 智能路径规划器
 *
 * 将全景空间网络建模为加权图，使用 A* 算法计算最优导航路径。
 * 应用场景：自动驾驶中的路径规划、全景空间自动巡航导航
 *
 * 图模型:
 *   - 节点(Node): 每个全景空间
 *   - 边(Edge): 空间之间的可达关系（由 tip.targetSpaceId 定义）
 *   - 权重(Weight): 综合距离、用户偏好、场景复杂度
 *
 * A* 算法:
 *   f(n) = g(n) + h(n)
 *   g(n) = 起点到当前节点的实际代价
 *   h(n) = 当前节点到终点的启发式估计（admissible heuristic）
 */

import type {SpaceConfig, Tip} from '../types'

/**
 * 图中的节点
 */
export type GraphNode = {
  /** 空间 ID */
  id: string
  /** 连接的邻居节点及其边权重 */
  neighbors: Map<string, EdgeWeight>
  /** 空间配置引用 */
  spaceConfig: SpaceConfig
  /** 节点位置（用于启发式估计） */
  position: {x: number; y: number; z: number}
}

/**
 * 边权重
 */
export type EdgeWeight = {
  /** 基础距离 */
  distance: number
  /** 场景切换难度 (0~1, 1=最难) */
  transitionDifficulty: number
  /** 用户偏好分数 (0~1, 1=最偏好) */
  userPreference: number
  /** 综合权重 */
  totalWeight: number
  /** 触发此跳转的 tip */
  tip: Tip
}

/**
 * A* 搜索结果
 */
export type PathResult = {
  /** 路径节点 ID 序列 */
  path: string[]
  /** 总代价 */
  totalCost: number
  /** 路径上每一步的详细信息 */
  steps: PathStep[]
  /** 是否找到路径 */
  found: boolean
}

/**
 * 路径步骤详情
 */
export type PathStep = {
  /** 出发空间 ID */
  fromSpaceId: string
  /** 目标空间 ID */
  toSpaceId: string
  /** 跳转使用的 tip */
  tip: Tip
  /** 该步代价 */
  cost: number
}

/**
 * 自动巡航配置
 */
export type AutoCruiseOptions = {
  /** 每个空间停留时间（ms） */
  stayDuration?: number
  /** 是否循环巡航 */
  loop?: boolean
  /** 巡航速度系数 (0.5 ~ 2.0) */
  speedFactor?: number
  /** 路径偏好权重 */
  preferenceWeights?: {
    /** 距离权重 */
    distance?: number
    /** 难度权重 */
    difficulty?: number
    /** 用户偏好权重 */
    preference?: number
  }
}

/**
 * 路径规划器配置
 */
export type PathPlannerOptions = {
  /** 默认边距离（当无法计算实际距离时） */
  defaultEdgeDistance?: number
  /** 启发式函数权重 (>1 加速搜索但可能非最优) */
  heuristicWeight?: number
}

/**
 * 最小堆（优先队列），用于 A* 算法的 Open Set
 */
class MinHeap<T> {
  private heap: {item: T; priority: number}[] = []

  push(item: T, priority: number): void {
    this.heap.push({item, priority})
    this._bubbleUp(this.heap.length - 1)
  }

  pop(): T | undefined {
    if (this.heap.length === 0) return undefined
    const top = this.heap[0]
    const last = this.heap.pop()!
    if (this.heap.length > 0) {
      this.heap[0] = last
      this._sinkDown(0)
    }
    return top.item
  }

  get size(): number {
    return this.heap.length
  }

  private _bubbleUp(idx: number): void {
    while (idx > 0) {
      const parentIdx = Math.floor((idx - 1) / 2)
      if (this.heap[parentIdx].priority <= this.heap[idx].priority) break
      ;[this.heap[parentIdx], this.heap[idx]] = [this.heap[idx], this.heap[parentIdx]]
      idx = parentIdx
    }
  }

  private _sinkDown(idx: number): void {
    const length = this.heap.length
    while (true) {
      let smallest = idx
      const left = 2 * idx + 1
      const right = 2 * idx + 2
      if (left < length && this.heap[left].priority < this.heap[smallest].priority) smallest = left
      if (right < length && this.heap[right].priority < this.heap[smallest].priority) smallest = right
      if (smallest === idx) break
      ;[this.heap[smallest], this.heap[idx]] = [this.heap[idx], this.heap[smallest]]
      idx = smallest
    }
  }
}

/**
 * A* 智能路径规划器
 */
export class IntelligentPathPlanner {
  private options: Required<PathPlannerOptions>
  private graph = new Map<string, GraphNode>()

  /** 用户访问次数记录（用于偏好学习） */
  private visitCounts = new Map<string, number>()

  /** 自动巡航状态 */
  private cruiseTimer: ReturnType<typeof setTimeout> | null = null
  private cruisePath: string[] = []
  private cruiseIndex = 0
  private isCruising = false

  constructor(options: PathPlannerOptions = {}) {
    this.options = {
      defaultEdgeDistance: options.defaultEdgeDistance ?? 10,
      heuristicWeight: options.heuristicWeight ?? 1.0
    }
  }

  /**
   * 从空间配置列表构建导航图
   * @param spacesConfig 空间配置数组
   */
  public buildGraph(spacesConfig: SpaceConfig[]): void {
    this.graph.clear()

    // 第一遍：创建所有节点
    for (const config of spacesConfig) {
      const node: GraphNode = {
        id: config.id,
        neighbors: new Map(),
        spaceConfig: config,
        position: this.estimateNodePosition(config, spacesConfig)
      }
      this.graph.set(config.id, node)
    }

    // 第二遍：根据 tips 中的 targetSpaceId 建立边
    for (const config of spacesConfig) {
      const sourceNode = this.graph.get(config.id)
      if (!sourceNode) continue

      for (const tip of config.tips ?? []) {
        if (!tip.targetSpaceId) continue
        const targetNode = this.graph.get(tip.targetSpaceId)
        if (!targetNode) continue

        const edgeWeight = this.computeEdgeWeight(sourceNode, targetNode, tip)
        sourceNode.neighbors.set(tip.targetSpaceId, edgeWeight)
      }
    }
  }

  /**
   * 估算节点在抽象空间中的位置（用于启发式函数）
   * 使用 tips 的位置信息推断空间的相对位置
   */
  private estimateNodePosition(
    config: SpaceConfig,
    allConfigs: SpaceConfig[]
  ): {x: number; y: number; z: number} {
    // 基于空间在配置列表中的索引分配位置（简单网格布局）
    const idx = allConfigs.findIndex(c => c.id === config.id)
    const gridSize = Math.ceil(Math.sqrt(allConfigs.length))
    return {
      x: (idx % gridSize) * this.options.defaultEdgeDistance,
      y: 0,
      z: Math.floor(idx / gridSize) * this.options.defaultEdgeDistance
    }
  }

  /**
   * 计算边权重
   * 综合公式: w = α × distance + β × difficulty - γ × preference
   */
  private computeEdgeWeight(source: GraphNode, target: GraphNode, tip: Tip): EdgeWeight {
    // 欧式距离
    const dx = source.position.x - target.position.x
    const dy = source.position.y - target.position.y
    const dz = source.position.z - target.position.z
    const distance = Math.sqrt(dx * dx + dy * dy + dz * dz) || this.options.defaultEdgeDistance

    // 场景切换难度：基于 tip 位置到中心的距离（越远越难看到）
    const tipDist = Math.sqrt(tip.position.x ** 2 + tip.position.y ** 2 + tip.position.z ** 2)
    const transitionDifficulty = Math.min(tipDist / 50, 1)

    // 用户偏好：基于历史访问次数
    const targetVisits = this.visitCounts.get(target.id) ?? 0
    const totalVisits = Array.from(this.visitCounts.values()).reduce((sum, v) => sum + v, 0) || 1
    const userPreference = targetVisits / totalVisits

    // 综合权重
    const totalWeight = distance * 0.5 + transitionDifficulty * 10 - userPreference * 5

    return {
      distance,
      transitionDifficulty,
      userPreference,
      totalWeight: Math.max(totalWeight, 0.1),
      tip
    }
  }

  /**
   * 启发式函数 h(n): 当前节点到目标节点的估计代价
   * 使用欧式距离作为 admissible heuristic（不会高估）
   */
  private heuristic(nodeId: string, goalId: string): number {
    const node = this.graph.get(nodeId)
    const goal = this.graph.get(goalId)
    if (!node || !goal) return 0

    const dx = node.position.x - goal.position.x
    const dy = node.position.y - goal.position.y
    const dz = node.position.z - goal.position.z
    return Math.sqrt(dx * dx + dy * dy + dz * dz) * this.options.heuristicWeight
  }

  /**
   * A* 路径搜索
   * @param startId 起始空间 ID
   * @param goalId 目标空间 ID
   * @returns 最优路径结果
   */
  public findPath(startId: string, goalId: string): PathResult {
    if (!this.graph.has(startId) || !this.graph.has(goalId)) {
      return {path: [], totalCost: Infinity, steps: [], found: false}
    }

    if (startId === goalId) {
      return {path: [startId], totalCost: 0, steps: [], found: true}
    }

    // A* 算法
    const openSet = new MinHeap<string>()
    const cameFrom = new Map<string, string>()
    const gScore = new Map<string, number>()
    const fScore = new Map<string, number>()
    const closedSet = new Set<string>()
    const edgeUsed = new Map<string, EdgeWeight>()

    gScore.set(startId, 0)
    fScore.set(startId, this.heuristic(startId, goalId))
    openSet.push(startId, fScore.get(startId)!)

    while (openSet.size > 0) {
      const current = openSet.pop()!

      if (current === goalId) {
        // 重构路径
        return this.reconstructPath(cameFrom, edgeUsed, current, gScore.get(current)!)
      }

      closedSet.add(current)

      const node = this.graph.get(current)
      if (!node) continue

      for (const [neighborId, edge] of node.neighbors) {
        if (closedSet.has(neighborId)) continue

        const tentativeG = (gScore.get(current) ?? Infinity) + edge.totalWeight

        if (tentativeG < (gScore.get(neighborId) ?? Infinity)) {
          cameFrom.set(neighborId, current)
          edgeUsed.set(neighborId, edge)
          gScore.set(neighborId, tentativeG)
          const f = tentativeG + this.heuristic(neighborId, goalId)
          fScore.set(neighborId, f)
          openSet.push(neighborId, f)
        }
      }
    }

    // 未找到路径
    return {path: [], totalCost: Infinity, steps: [], found: false}
  }

  /**
   * 重构 A* 搜索路径
   */
  private reconstructPath(
    cameFrom: Map<string, string>,
    edgeUsed: Map<string, EdgeWeight>,
    current: string,
    totalCost: number
  ): PathResult {
    const path: string[] = [current]
    const steps: PathStep[] = []

    let node = current
    while (cameFrom.has(node)) {
      const prev = cameFrom.get(node)!
      const edge = edgeUsed.get(node)!
      steps.unshift({
        fromSpaceId: prev,
        toSpaceId: node,
        tip: edge.tip,
        cost: edge.totalWeight
      })
      path.unshift(prev)
      node = prev
    }

    return {path, totalCost, steps, found: true}
  }

  /**
   * 查找从起点可达的所有空间（BFS）
   * @param startId 起始空间 ID
   * @returns 可达空间 ID 列表
   */
  public findReachable(startId: string): string[] {
    const visited = new Set<string>()
    const queue: string[] = [startId]
    visited.add(startId)

    while (queue.length > 0) {
      const current = queue.shift()!
      const node = this.graph.get(current)
      if (!node) continue

      for (const neighborId of node.neighbors.keys()) {
        if (!visited.has(neighborId)) {
          visited.add(neighborId)
          queue.push(neighborId)
        }
      }
    }

    return Array.from(visited)
  }

  /**
   * 计算覆盖所有空间的最优巡航路径（TSP 近似）
   * 使用贪心最近邻算法
   * @param startId 起始空间 ID
   * @returns 巡航路径
   */
  public computeCruisePath(startId: string): PathResult {
    const reachable = this.findReachable(startId)
    if (reachable.length <= 1) {
      return {path: [startId], totalCost: 0, steps: [], found: true}
    }

    const visited = new Set<string>([startId])
    const fullPath: string[] = [startId]
    const fullSteps: PathStep[] = []
    let totalCost = 0
    let current = startId

    while (visited.size < reachable.length) {
      // 找到最近的未访问节点
      let bestNext = ''
      let bestCost = Infinity
      let bestResult: PathResult | null = null

      for (const nodeId of reachable) {
        if (visited.has(nodeId)) continue
        const result = this.findPath(current, nodeId)
        if (result.found && result.totalCost < bestCost) {
          bestCost = result.totalCost
          bestNext = nodeId
          bestResult = result
        }
      }

      if (!bestNext || !bestResult) break

      // 将子路径添加到完整路径（跳过第一个节点因为已在路径中）
      for (let i = 1; i < bestResult.path.length; i++) {
        fullPath.push(bestResult.path[i])
      }
      fullSteps.push(...bestResult.steps)
      totalCost += bestCost
      visited.add(bestNext)
      current = bestNext
    }

    return {path: fullPath, totalCost, steps: fullSteps, found: true}
  }

  /**
   * 记录用户访问（用于偏好学习）
   * @param spaceId 访问的空间 ID
   */
  public recordVisit(spaceId: string): void {
    this.visitCounts.set(spaceId, (this.visitCounts.get(spaceId) ?? 0) + 1)
  }

  /**
   * 开始自动巡航
   * @param startId 起始空间 ID
   * @param onSwitch 空间切换回调
   * @param options 巡航配置
   */
  public startAutoCruise(
    startId: string,
    onSwitch: (step: PathStep) => void,
    options: AutoCruiseOptions = {}
  ): void {
    const {stayDuration = 3000, loop = false, speedFactor = 1.0} = options

    if (this.isCruising) this.stopAutoCruise()

    // 根据偏好权重重新计算边权重
    if (options.preferenceWeights) {
      this.updateEdgeWeights(options.preferenceWeights)
    }

    const cruiseResult = this.computeCruisePath(startId)
    if (!cruiseResult.found || cruiseResult.steps.length === 0) return

    this.isCruising = true
    this.cruisePath = cruiseResult.path
    this.cruiseIndex = 0

    const executeStep = () => {
      if (!this.isCruising) return
      if (this.cruiseIndex >= cruiseResult.steps.length) {
        if (loop) {
          this.cruiseIndex = 0
        } else {
          this.isCruising = false
          return
        }
      }

      const step = cruiseResult.steps[this.cruiseIndex]
      onSwitch(step)
      this.recordVisit(step.toSpaceId)
      this.cruiseIndex++

      this.cruiseTimer = setTimeout(executeStep, stayDuration / speedFactor)
    }

    this.cruiseTimer = setTimeout(executeStep, stayDuration / speedFactor)
  }

  /**
   * 停止自动巡航
   */
  public stopAutoCruise(): void {
    this.isCruising = false
    if (this.cruiseTimer) {
      clearTimeout(this.cruiseTimer)
      this.cruiseTimer = null
    }
  }

  /**
   * 获取巡航状态
   */
  public getCruiseStatus(): {isCruising: boolean; currentIndex: number; totalSteps: number} {
    return {
      isCruising: this.isCruising,
      currentIndex: this.cruiseIndex,
      totalSteps: this.cruisePath.length
    }
  }

  /**
   * 更新边权重（基于用户偏好权重）
   */
  private updateEdgeWeights(weights: NonNullable<AutoCruiseOptions['preferenceWeights']>): void {
    const {distance: wDist = 0.5, difficulty: wDiff = 0.3, preference: wPref = 0.2} = weights

    for (const [, node] of this.graph) {
      for (const [neighborId, edge] of node.neighbors) {
        const targetVisits = this.visitCounts.get(neighborId) ?? 0
        const totalVisits = Array.from(this.visitCounts.values()).reduce((sum, v) => sum + v, 0) || 1
        edge.userPreference = targetVisits / totalVisits
        edge.totalWeight = Math.max(
          wDist * edge.distance + wDiff * edge.transitionDifficulty * 10 - wPref * edge.userPreference * 5,
          0.1
        )
      }
    }
  }

  /**
   * 获取图的统计信息
   */
  public getGraphStats(): {
    nodeCount: number
    edgeCount: number
    avgDegree: number
    isConnected: boolean
  } {
    let edgeCount = 0
    for (const [, node] of this.graph) {
      edgeCount += node.neighbors.size
    }

    const nodeCount = this.graph.size
    const avgDegree = nodeCount > 0 ? edgeCount / nodeCount : 0

    // 检查连通性
    let isConnected = false
    if (nodeCount > 0) {
      const firstId = this.graph.keys().next().value as string
      const reachable = this.findReachable(firstId)
      isConnected = reachable.length === nodeCount
    }

    return {nodeCount, edgeCount, avgDegree, isConnected}
  }

  /**
   * 销毁
   */
  public destroy(): void {
    this.stopAutoCruise()
    this.graph.clear()
    this.visitCounts.clear()
  }
}
