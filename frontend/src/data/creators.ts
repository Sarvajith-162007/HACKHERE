export interface CreatorProfile {
  id: string;
  name: string;
  initials: string;
  degree: string;
  institution: string;
  /**
   * Drop actual team member photographs into public/images/creators/ using the exact
   * filename below (or update this path). When the file is missing, a clean,
   * neutral placeholder is rendered automatically—no artificial faces are generated.
   */
  photoPath: string;
}

export const CREATORS: CreatorProfile[] = [
  {
    id: 'pruthivika',
    name: 'Pruthivika',
    initials: 'P',
    degree: 'Artificial Intelligence and Machine Learning',
    institution: 'Coimbatore Institute of Technology, Coimbatore',
    photoPath: '/images/creators/pruthivika.jpg',
  },
  {
    id: 'sarvajith-sri-ram',
    name: 'Sarvajith Sri Ram',
    initials: 'SR',
    degree: 'Artificial Intelligence and Machine Learning',
    institution: 'Coimbatore Institute of Technology, Coimbatore',
    photoPath: '/images/creators/sarvajith-sri-ram.jpg',
  },
  {
    id: 'naveenya',
    name: 'Naveenya',
    initials: 'NY',
    degree: 'Artificial Intelligence and Machine Learning',
    institution: 'Coimbatore Institute of Technology, Coimbatore',
    photoPath: '/images/creators/naveenya.jpg',
  },
  {
    id: 'naveena',
    name: 'Naveena',
    initials: 'NV',
    degree: 'Artificial Intelligence and Machine Learning',
    institution: 'Coimbatore Institute of Technology, Coimbatore',
    photoPath: '/images/creators/naveena.jpg',
  },
];
