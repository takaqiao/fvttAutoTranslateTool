// The sidebar keeps every track under an expanded folder in the DOM. Leave the
// row and its grid transition in place and skip just the collapsed track list.
export const PLAYLIST_STYLE_ID='av-v14-hotfix-collapsed-playlists';
export const PLAYLIST_CSS=`#playlists .directory-list .playlist:not(.expanded) > .expandable > .wrapper > .playlist-sounds {
  content-visibility: hidden;
  transition: content-visibility 0s 250ms allow-discrete;
}
`;

export function installCollapsedPlaylistsPatch({runtime=globalThis,report=()=>{}}={}){
  const finish=status=>{
    const result={feature:'collapsedPlaylists',status};
    report(result);
    return result;
  };
  const doc=runtime.document;
  if(!doc?.head||!doc.createElement)return finish('unsupported-runtime');
  if(doc.getElementById(PLAYLIST_STYLE_ID))return finish('already-installed');
  const style=doc.createElement('style');
  style.id=PLAYLIST_STYLE_ID;
  style.textContent=PLAYLIST_CSS;
  doc.head.append(style);
  return finish('installed');
}
