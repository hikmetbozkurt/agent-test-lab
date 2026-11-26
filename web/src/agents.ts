export const agents = {
  sender: {
    name: 'Agent 1',
    callSign: 'A-01',
    direction: 1,
    sculpture: {
      seed: 421,
      verticalSpacing: 0.042,
      angularSpacing: 0.078,
      contourSpacing: 0.069,
      connectivity: { pattern: 'directional', sweep: 2.15 },
      filamentDensity: 0.38,
      fragmentDensity: 0.031,
      fragmentLift: 0.032,
      accent: '#8cb6e3',
    },
    role: 'Sends and receives messages',
    description: 'Agent 1 can send or receive discrete symbols. Its role depends on the active communication event.',
  },
  receiver: {
    name: 'Agent 2',
    callSign: 'A-02',
    direction: -1,
    sculpture: {
      seed: 809,
      verticalSpacing: 0.040,
      angularSpacing: 0.073,
      contourSpacing: 0.054,
      connectivity: { pattern: 'triangulated', closure: 0.97 },
      filamentDensity: 0.53,
      fragmentDensity: 0.047,
      fragmentLift: 0.079,
      accent: '#d9ad7d',
    },
    role: 'Sends and receives messages',
    description: 'Agent 2 has its own amber filament network. Incoming and outgoing messages activate nodes on that network.',
  },
} as const;

export type AgentRole = keyof typeof agents;
