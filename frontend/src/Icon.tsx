const paths = {
  overview: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  network: 'M8 8l8 8m0-8-8 8 M4 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0 M16 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0 M4 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0 M16 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
  transaction: 'M4 7h15m-4-4 4 4-4 4M20 17H5m4-4-4 4 4 4',
  entity: 'M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8Zm-8 8v-1a5 5 0 0 1 5-5h6a5 5 0 0 1 5 5v1',
  queue: 'M9 5H5a1 1 0 0 0-1 1v14h16V6a1 1 0 0 0-1-1h-4 M9 5V3h6v4H9z M8 12h8m-8 4h6',
  data: 'M4 6c0-4 16-4 16 0s-16 4-16 0Zm0 0v6c0 4 16 4 16 0V6M4 12v6c0 4 16 4 16 0v-6',
  lab: 'M9 3h6m-5 0v7L5 19a1 1 0 0 0 1 2h12a1 1 0 0 0 1-2l-5-9V3M8 15h8',
  trend: 'M3 13h4l3-7 4 12 3-7h4',
  evidence: 'M7 3h8l4 4v14H5V3z M14 3v5h5M8 12h8m-8 4h5',
  system: 'M4 5h16v11H4z M9 20h6m-3-4v4',
  search: 'M15.5 15.5 21 21M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Z',
  arrow: 'M4 12h15m-6-6 6 6-6 6',
  chevron: 'm9 6 6 6-6 6',
  shield: 'M12 3l7 3v5c0 5-3 8-7 10-4-2-7-5-7-10V6z M9 12l2 2 4-4',
  warning: 'M12 3 3 20h18z M12 9v4m0 3h.01',
  clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0Zm-9-5v5l3 2',
  calendar: 'M5 5h14v15H5zM8 3v4m8-4v4M5 10h14',
  layers: 'm12 3 9 5-9 5-9-5zM3 12l9 5 9-5M3 16l9 5 9-5',
};

export type IconName = keyof typeof paths;

export function Icon({ name, size = 17 }: { name: IconName; size?: number }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24"
    fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round">
    <path d={paths[name]} />
  </svg>;
}
